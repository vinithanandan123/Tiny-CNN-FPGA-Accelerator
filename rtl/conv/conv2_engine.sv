`timescale 1ns/1ps

module conv2_engine #(
    parameter WEIGHT_FILE = "python_model/export/weights/conv2_weight.hex",
    parameter BIAS_FILE   = "python_model/export/weights/conv2_bias.hex",
    parameter logic [15:0] REQUANT_MULT  = 16'd4039,
    parameter logic [4:0]  REQUANT_SHIFT = 5'd21
) (
    input  logic         clk,
    input  logic         rst_n,
    input  logic         start,

    // Input feature-map memory (13x13 = 169 locations, 8 channels x 8-bit = 64-bit)
    output logic [7:0]   in_addr,
    input  logic [63:0]  in_data,

    // Output feature-map stream (11x11, 16 channels x 8-bit = 128-bit)
    output logic         out_valid,
    output logic [4:0]   out_row,
    output logic [4:0]   out_col,
    output logic [127:0] out_data,

    output logic         busy,
    output logic         done
);

    localparam int IN_W   = 13;
    localparam int OUT_H  = 11;
    localparam int OUT_W  = 11;
    localparam int LANES  = 8;

    // Weight ROM: [16, 8, 3, 3] = 1152 INT8; Bias ROM: 16 INT32
    logic signed [7:0]  weight_rom [0:1151];
    logic signed [31:0] bias_rom   [0:15];

    initial begin
        $readmemh(WEIGHT_FILE, weight_rom);
        $readmemh(BIAS_FILE, bias_rom);
    end

    typedef enum logic [1:0] {
        S_IDLE      = 2'd0,
        S_CLEAR     = 2'd1,
        S_MAC       = 2'd2,
        S_WRITE_GRP = 2'd3
    } state_t;

    state_t state;

    logic [4:0] r, c;          // Output row/col: 0..10
    logic       fg;            // Filter group: 0 (filters 0..7), 1 (filters 8..15)
    logic [2:0] ic;            // Input channel: 0..7
    logic [1:0] kr, kc;        // Kernel row/col: 0..2
    logic [63:0] low_grp_reg;  // Holds filters 0..7 while computing filters 8..15

    logic [7:0]  cur_act;
    logic [6:0]  w_inner_idx;  // ic*9 + kr*3 + kc (0..71)

    // MAC array signals
    logic         mac_clear;
    logic         mac_en;
    logic [63:0]  mac_act_in;
    logic [63:0]  mac_wt_in;
    logic [127:0] mac_prod_unused;
    logic [255:0] mac_acc_out;
    logic [7:0]   mac_ovf_unused;
    logic [63:0]  req_out;

    assign in_addr     = ((r + {3'd0, kr}) * IN_W) + (c + {3'd0, kc});
    assign cur_act     = in_data[ic*8 +: 8];
    assign mac_act_in  = {8{cur_act}};
    assign w_inner_idx = ({4'd0, ic} * 7'd9) + ({5'd0, kr} * 7'd3) + {5'd0, kc};

    genvar lane;
    generate
        for (lane = 0; lane < LANES; lane = lane + 1) begin : gen_lane
            wire [3:0] f_idx = fg ? (4'd8 + lane[3:0]) : lane[3:0];

            assign mac_wt_in[lane*8 +: 8] = weight_rom[(f_idx * 72) + w_inner_idx];

            requantize u_req (
                .acc_in     ($signed(mac_acc_out[lane*32 +: 32])),
                .bias_in    (bias_rom[f_idx]),
                .mult       (REQUANT_MULT),
                .shift      (REQUANT_SHIFT),
                .apply_relu (1'b1),
                .data_out   (req_out[lane*8 +: 8])
            );
        end
    endgenerate

    mac_array #(.NUM_LANES(LANES)) u_mac_array (
        .clk       (clk),
        .rst_n     (rst_n),
        .clear     (mac_clear),
        .en        (mac_en),
        .act_in    (mac_act_in),
        .weight_in (mac_wt_in),
        .prod_out  (mac_prod_unused),
        .acc_out   (mac_acc_out),
        .overflow  (mac_ovf_unused)
    );

    assign mac_clear = (state == S_CLEAR);
    assign mac_en    = (state == S_MAC);
    assign busy      = (state != S_IDLE);

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state       <= S_IDLE;
            r           <= 5'd0;
            c           <= 5'd0;
            fg          <= 1'b0;
            ic          <= 3'd0;
            kr          <= 2'd0;
            kc          <= 2'd0;
            low_grp_reg <= 64'd0;
            out_valid   <= 1'b0;
            out_row     <= 5'd0;
            out_col     <= 5'd0;
            out_data    <= 128'd0;
            done        <= 1'b0;
        end else begin
            out_valid <= 1'b0;
            done      <= 1'b0;

            case (state)
                S_IDLE: begin
                    if (start) begin
                        r     <= 5'd0;
                        c     <= 5'd0;
                        fg    <= 1'b0;
                        ic    <= 3'd0;
                        kr    <= 2'd0;
                        kc    <= 2'd0;
                        state <= S_CLEAR;
                    end
                end

                S_CLEAR: begin
                    ic    <= 3'd0;
                    kr    <= 2'd0;
                    kc    <= 2'd0;
                    state <= S_MAC;
                end

                S_MAC: begin
                    if (kc == 2'd2) begin
                        kc <= 2'd0;
                        if (kr == 2'd2) begin
                            kr <= 2'd0;
                            if (ic == 3'd7) begin
                                ic    <= 3'd0;
                                state <= S_WRITE_GRP;
                            end else begin
                                ic <= ic + 3'd1;
                            end
                        end else begin
                            kr <= kr + 2'd1;
                        end
                    end else begin
                        kc <= kc + 2'd1;
                    end
                end

                S_WRITE_GRP: begin
                    if (!fg) begin
                        low_grp_reg <= req_out;
                        fg          <= 1'b1;
                        state       <= S_CLEAR;
                    end else begin
                        out_valid <= 1'b1;
                        out_row   <= r;
                        out_col   <= c;
                        out_data  <= {req_out, low_grp_reg};
                        fg        <= 1'b0;

                        if (c == OUT_W - 1) begin
                            c <= 5'd0;
                            if (r == OUT_H - 1) begin
                                r     <= 5'd0;
                                done  <= 1'b1;
                                state <= S_IDLE;
                            end else begin
                                r     <= r + 5'd1;
                                state <= S_CLEAR;
                            end
                        end else begin
                            c     <= c + 5'd1;
                            state <= S_CLEAR;
                        end
                    end
                end

                default: state <= S_IDLE;
            endcase
        end
    end

endmodule
