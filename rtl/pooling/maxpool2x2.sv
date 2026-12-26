`timescale 1ns/1ps

module maxpool2x2 #(
    parameter int CHANNELS = 8,
    parameter int IN_H     = 26,
    parameter int IN_W     = 26
) (
    input  logic                     clk,
    input  logic                     rst_n,
    input  logic                     start,

    // Input feature-map read interface (combinational read)
    output logic [9:0]               in_addr,
    input  logic [CHANNELS*8-1:0]    in_data,

    // Pooled output stream
    output logic                     out_valid,
    output logic [4:0]               out_row,
    output logic [4:0]               out_col,
    output logic [CHANNELS*8-1:0]    out_data,

    output logic                     busy,
    output logic                     done
);

    localparam int OUT_H = IN_H / 2;
    localparam int OUT_W = IN_W / 2;

    typedef enum logic [1:0] {
        S_IDLE  = 2'd0,
        S_POOL  = 2'd1,
        S_WRITE = 2'd2
    } state_t;

    state_t state;

    logic [4:0] r, c;          // Output row/col
    logic [1:0] step;          // 0:(0,0), 1:(0,1), 2:(1,0), 3:(1,1)
    logic [CHANNELS*8-1:0] max_reg;

    wire [5:0] cur_r = {r, 1'b0} + {5'd0, step[1]};
    wire [5:0] cur_c = {c, 1'b0} + {5'd0, step[0]};

    assign in_addr  = (cur_r * IN_W) + cur_c;
    assign out_data = max_reg;
    assign busy     = (state != S_IDLE);

    // Parallel per-channel max registers
    genvar ch;
    generate
        for (ch = 0; ch < CHANNELS; ch = ch + 1) begin : gen_ch
            wire [7:0] pix_in  = in_data[ch*8 +: 8];
            wire [7:0] cur_max = max_reg[ch*8 +: 8];

            always_ff @(posedge clk or negedge rst_n) begin
                if (!rst_n) begin
                    max_reg[ch*8 +: 8] <= 8'd0;
                end else if (state == S_POOL) begin
                    if (step == 2'd0)
                        max_reg[ch*8 +: 8] <= pix_in;
                    else if (pix_in > cur_max)
                        max_reg[ch*8 +: 8] <= pix_in;
                end
            end
        end
    endgenerate

    // Control FSM
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state     <= S_IDLE;
            r         <= 5'd0;
            c         <= 5'd0;
            step      <= 2'd0;
            out_valid <= 1'b0;
            out_row   <= 5'd0;
            out_col   <= 5'd0;
            done      <= 1'b0;
        end else begin
            out_valid <= 1'b0;
            done      <= 1'b0;

            case (state)
                S_IDLE: begin
                    if (start) begin
                        r     <= 5'd0;
                        c     <= 5'd0;
                        step  <= 2'd0;
                        state <= S_POOL;
                    end
                end

                S_POOL: begin
                    if (step == 2'd3) begin
                        step  <= 2'd0;
                        state <= S_WRITE;
                    end else begin
                        step  <= step + 2'd1;
                    end
                end

                S_WRITE: begin
                    out_valid <= 1'b1;
                    out_row   <= r;
                    out_col   <= c;

                    if (c == OUT_W - 1) begin
                        c <= 5'd0;
                        if (r == OUT_H - 1) begin
                            r     <= 5'd0;
                            done  <= 1'b1;
                            state <= S_IDLE;
                        end else begin
                            r     <= r + 5'd1;
                            state <= S_POOL;
                        end
                    end else begin
                        c     <= c + 5'd1;
                        state <= S_POOL;
                    end
                end

                default: state <= S_IDLE;
            endcase
        end
    end

endmodule
