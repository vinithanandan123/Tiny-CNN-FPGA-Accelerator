`timescale 1ns/1ps

module conv1_engine #(
    parameter WEIGHT_FILE = "python_model/export/weights/conv1_weight.hex",
    parameter BIAS_FILE   = "python_model/export/weights/conv1_bias.hex",
    parameter logic [15:0] REQUANT_MULT  = 16'd2018,
    parameter logic [4:0]  REQUANT_SHIFT = 5'd20
) (
    input  logic        clk,
    input  logic        rst_n,
    input  logic        start,

    // Input image memory interface (28x28 = 784 UINT8 pixels, combinational read)
    output logic [9:0]  in_addr,
    input  logic [7:0]  in_data,

    // Output feature map stream (8 channels x 8-bit UINT8 per (row, col), 26x26)
    output logic        out_valid,
    output logic [4:0]  out_row,
    output logic [4:0]  out_col,
    output logic [63:0] out_data,

    output logic        busy,
    output logic        done
);

    localparam int IN_W   = 28;
    localparam int OUT_H  = 26;
    localparam int OUT_W  = 26;
    localparam int FILTERS = 8;

    // Weight ROM (8 filters x 9 weights = 72 INT8) and Bias ROM (8 INT32)
    logic signed [7:0]  weight_rom [0:71];
    logic signed [31:0] bias_rom   [0:7];

    initial begin
        $readmemh(WEIGHT_FILE, weight_rom);
        $readmemh(BIAS_FILE, bias_rom);
    end

    // FSM states
    typedef enum logic [1:0] {
        S_IDLE  = 2'd0,
        S_CLEAR = 2'd1,
        S_MAC   = 2'd2,
        S_WRITE = 2'd3
    } state_t;

    state_t state;

    logic [4:0] r, c;        // Output row/col: 0..25
    logic [1:0] kr, kc;      // Kernel row/col: 0..2
    logic [3:0] k_idx;       // Kernel flat index: 0..8

    // MAC array signals
    logic        mac_clear;
    logic        mac_en;
    logic [63:0] mac_act_in;
    logic [63:0] mac_wt_in;
    logic [127:0] mac_prod_unused;
    logic [255:0] mac_acc_out;
    logic [7:0]   mac_ovf_unused;

    // Requantized 8-channel output
    logic [63:0] req_out;

    // Address generation for current (r + kr, c + kc)
    assign in_addr = ((r + {3'd0, kr}) * IN_W) + (c + {3'd0, kc});
    assign k_idx   = ({2'd0, kr} * 4'd3) + {2'd0, kc};

    // Broadcast same input pixel to all 8 MAC lanes
    assign mac_act_in = {8{in_data}};

    // Fetch 8 filter weights in parallel for current kernel tap k_idx
    genvar f;
    generate
        for (f = 0; f < FILTERS; f = f + 1) begin : gen_wt_req
            assign mac_wt_in[f*8 +: 8] = weight_rom[f*9 + k_idx];

            requantize u_req (
                .acc_in     ($signed(mac_acc_out[f*32 +: 32])),
                .bias_in    (bias_rom[f]),
                .mult       (REQUANT_MULT),
                .shift      (REQUANT_SHIFT),
                .apply_relu (1'b1),
                .data_out   (req_out[f*8 +: 8])
            );
        end
    endgenerate

    mac_array #(.NUM_LANES(FILTERS)) u_mac_array (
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

    // Control FSM
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state     <= S_IDLE;
            r         <= 5'd0;
            c         <= 5'd0;
            kr        <= 2'd0;
            kc        <= 2'd0;
            out_valid <= 1'b0;
            out_row   <= 5'd0;
            out_col   <= 5'd0;
            out_data  <= 64'd0;
            done      <= 1'b0;
        end else begin
            out_valid <= 1'b0;
            done      <= 1'b0;

            case (state)
                S_IDLE: begin
                    if (start) begin
                        r     <= 5'd0;
                        c     <= 5'd0;
                        kr    <= 2'd0;
                        kc    <= 2'd0;
                        state <= S_CLEAR;
                    end
                end

                S_CLEAR: begin
                    kr    <= 2'd0;
                    kc    <= 2'd0;
                    state <= S_MAC;
                end

                S_MAC: begin
                    if (kc == 2'd2) begin
                        kc <= 2'd0;
                        if (kr == 2'd2) begin
                            kr    <= 2'd0;
                            state <= S_WRITE;
                        end else begin
                            kr <= kr + 2'd1;
                        end
                    end else begin
                        kc <= kc + 2'd1;
                    end
                end

                S_WRITE: begin
                    out_valid <= 1'b1;
                    out_row   <= r;
                    out_col   <= c;
                    out_data  <= req_out;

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

                default: state <= S_IDLE;
            endcase
        end
    end

endmodule
