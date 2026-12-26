`timescale 1ns/1ps

module relu (
    input  logic signed [31:0] data_in,
    output logic signed [31:0] data_out
);

    assign data_out = (data_in[31]) ? 32'sd0 : data_in;

endmodule
