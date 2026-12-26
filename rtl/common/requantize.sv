`timescale 1ns/1ps

module requantize (
    input  logic signed [31:0] acc_in,
    input  logic signed [31:0] bias_in,
    input  logic [15:0]        mult,
    input  logic [4:0]         shift,
    input  logic               apply_relu,
    output logic [7:0]         data_out
);

    logic signed [31:0] biased;
    logic signed [31:0] post_relu;
    logic signed [48:0] scaled;
    logic signed [48:0] rounded;
    logic signed [48:0] shifted;
    logic signed [48:0] round_const;

    assign biased      = acc_in + bias_in;
    assign post_relu   = (apply_relu && biased[31]) ? 32'sd0 : biased;
    assign scaled      = post_relu * $signed({1'b0, mult});
    assign round_const = (shift == 5'd0) ? 49'sd0 : (49'sd1 <<< (shift - 5'd1));
    assign rounded     = scaled + round_const;
    assign shifted     = rounded >>> shift;

    assign data_out    = (shifted <= 49'sd0)   ? 8'd0   :
                         (shifted >= 49'sd255) ? 8'd255 :
                                                 shifted[7:0];

endmodule
