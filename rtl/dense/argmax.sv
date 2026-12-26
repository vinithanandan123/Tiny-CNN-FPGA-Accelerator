
`timescale 1ns/1ps

module argmax #(
    parameter int NUM_CLASSES = 10
) (
    input  logic [NUM_CLASSES*32-1:0] scores_in,
    output logic [3:0]                max_index,
    output logic signed [31:0]        max_value
);

    localparam integer TREE_LEAVES = 2 ** $clog2(NUM_CLASSES);

    logic signed [31:0] tree_score [0:2*TREE_LEAVES-2];
    logic        [3:0]  tree_index [0:2*TREE_LEAVES-2];

    genvar i;
    generate
        for (i = 0; i < TREE_LEAVES; i = i + 1) begin : gen_leaf
            if (i < NUM_CLASSES) begin : valid_leaf
                assign tree_score[TREE_LEAVES-1+i] =
                    $signed(scores_in[i*32 +: 32]);
                assign tree_index[TREE_LEAVES-1+i] = i;
            end else begin : padding_leaf
                assign tree_score[TREE_LEAVES-1+i] = 32'sh80000000;
                assign tree_index[TREE_LEAVES-1+i] = 4'hF;
            end
        end

        for (i = 0; i < TREE_LEAVES-1; i = i + 1) begin : gen_tree
            assign tree_score[i] =
                ($signed(tree_score[2*i+1]) >= $signed(tree_score[2*i+2]))
                ? tree_score[2*i+1] : tree_score[2*i+2];

            assign tree_index[i] =
                ($signed(tree_score[2*i+1]) >= $signed(tree_score[2*i+2]))
                ? tree_index[2*i+1] : tree_index[2*i+2];
        end
    endgenerate

    assign max_index = tree_index[0];
    assign max_value = tree_score[0];

endmodule
