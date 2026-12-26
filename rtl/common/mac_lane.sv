`timescale 1ns/1ps

module mac_lane (
    input  logic               clk,
    input  logic               rst_n,      // Active-low reset
    input  logic               clear,      // Synchronous clear
    input  logic               en,         // Multiply-accumulate enable
    input  logic [7:0]         act_in,     // UINT8 activation (0 to 255)
    input  logic signed [7:0]  weight_in,  // INT8 weight (-128 to +127)
    output logic signed [15:0] prod_out,   // Signed 16-bit product
    output logic signed [31:0] acc_out,    // Signed 32-bit accumulator
    output logic               overflow    // Sticky signed 32-bit overflow flag
);

    logic signed [8:0]  act_signed;
    logic signed [15:0] product;
    logic signed [31:0] product_ext;
    logic signed [31:0] next_acc;
    logic               ovf_detect;

    assign act_signed  = $signed({1'b0, act_in});
    assign product     = act_signed * weight_in;
    assign product_ext = {{16{product[15]}}, product};
    assign next_acc    = acc_out + product_ext;
    assign ovf_detect  = (~acc_out[31] & ~product_ext[31] &  next_acc[31]) |
                         ( acc_out[31] &  product_ext[31] & ~next_acc[31]);
    assign prod_out    = product;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            acc_out  <= 32'sd0;
            overflow <= 1'b0;
        end else if (clear) begin
            acc_out  <= 32'sd0;
            overflow <= 1'b0;
        end else if (en) begin
            acc_out  <= next_acc;
            if (ovf_detect) begin
                overflow <= 1'b1;
            end
        end
    end

endmodule
