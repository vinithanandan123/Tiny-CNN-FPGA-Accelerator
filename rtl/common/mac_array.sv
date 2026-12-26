`timescale 1ns/1ps

module mac_array #(
    parameter int NUM_LANES = 8
) (
    input  logic                     clk,
    input  logic                     rst_n,
    input  logic                     clear,
    input  logic                     en,
    input  logic [NUM_LANES*8-1:0]   act_in,     // 8 x UINT8 packed activations
    input  logic [NUM_LANES*8-1:0]   weight_in,  // 8 x INT8 packed weights
    output logic [NUM_LANES*16-1:0]  prod_out,   // 8 x signed 16-bit products
    output logic [NUM_LANES*32-1:0]  acc_out,    // 8 x signed 32-bit accumulators
    output logic [NUM_LANES-1:0]     overflow    // 1 overflow flag per lane
);

    genvar i;
    generate
        for (i = 0; i < NUM_LANES; i = i + 1) begin : gen_lane
            logic [7:0]         lane_act;
            logic signed [7:0]  lane_weight;
            logic signed [15:0] lane_prod;
            logic signed [31:0] lane_acc;

            assign lane_act    = act_in[i*8 +: 8];
            assign lane_weight = $signed(weight_in[i*8 +: 8]);

            mac_lane u_mac_lane (
                .clk       (clk),
                .rst_n     (rst_n),
                .clear     (clear),
                .en        (en),
                .act_in    (lane_act),
                .weight_in (lane_weight),
                .prod_out  (lane_prod),
                .acc_out   (lane_acc),
                .overflow  (overflow[i])
            );

            assign prod_out[i*16 +: 16] = lane_prod;
            assign acc_out[i*32 +: 32]  = lane_acc;
        end
    endgenerate

endmodule
