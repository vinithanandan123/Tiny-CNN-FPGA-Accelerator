`timescale 1ns/1ps

module dense_engine #(
    parameter WEIGHT_FILE = "python_model/export/weights/fc_weight.hex",
    parameter BIAS_FILE   = "python_model/export/weights/fc_bias.hex"
) (
    input  logic         clk,
    input  logic         rst_n,
    input  logic         start,

    // Pool2 feature-map memory (5x5 = 25 locations, 16 channels x 8-bit = 128-bit)
    output logic [4:0]   in_addr,
    input  logic [127:0] in_data,

    // Output classification & scores
    output logic [319:0] scores_out,      // 10 x signed 32-bit class scores
    output logic [3:0]   predicted_digit, // 0..9
    output logic         busy,
    output logic         done
);

    localparam int NUM_CLASSES = 10;
    localparam int NUM_FEATS   = 400;

    // Weight ROM: [10, 400] = 4000 INT8; Bias ROM: 10 INT32
    logic signed [7:0]  weight_rom [0:3999];
    logic signed [31:0] bias_rom   [0:9];

    initial begin
        $readmemh(WEIGHT_FILE, weight_rom);
        $readmemh(BIAS_FILE, bias_rom);
    end

    typedef enum logic [1:0] {
        S_IDLE  = 2'd0,
        S_CLEAR = 2'd1,
        S_MAC   = 2'd2,
        S_DONE  = 2'd3
    } state_t;

    state_t state;

    logic [3:0] ch;       // 0..15
    logic [4:0] pos;      // 0..24 (5x5 spatial index)
    logic [8:0] feat_idx; // 0..399 (ch*25 + pos)

    logic [7:0]   cur_act;
    logic         mac_clear;
    logic         mac_en;
    logic [79:0]  mac_act_in;
    logic [79:0]  mac_wt_in;
    logic [159:0] mac_prod_unused;
    logic [319:0] mac_acc_out;
    logic [9:0]   mac_ovf_unused;
    logic [319:0] biased_scores;
    logic [3:0]   argmax_idx;
    logic signed [31:0] argmax_val_unused;

    assign in_addr    = pos;
    assign cur_act    = in_data[ch*8 +: 8];
    assign mac_act_in = {NUM_CLASSES{cur_act}};

    genvar cls;
    generate
        for (cls = 0; cls < NUM_CLASSES; cls = cls + 1) begin : gen_cls
            assign mac_wt_in[cls*8 +: 8] = weight_rom[(cls * NUM_FEATS) + feat_idx];
            assign biased_scores[cls*32 +: 32] = $signed(mac_acc_out[cls*32 +: 32]) + bias_rom[cls];
        end
    endgenerate

    mac_array #(.NUM_LANES(NUM_CLASSES)) u_mac_array (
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

    argmax #(.NUM_CLASSES(NUM_CLASSES)) u_argmax (
        .scores_in (biased_scores),
        .max_index (argmax_idx),
        .max_value (argmax_val_unused)
    );

    assign mac_clear = (state == S_CLEAR);
    assign mac_en    = (state == S_MAC);
    assign busy      = (state != S_IDLE);

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state           <= S_IDLE;
            ch              <= 4'd0;
            pos             <= 5'd0;
            feat_idx        <= 9'd0;
            scores_out      <= 320'd0;
            predicted_digit <= 4'd0;
            done            <= 1'b0;
        end else begin
            done <= 1'b0;

            case (state)
                S_IDLE: begin
                    if (start) begin
                        ch       <= 4'd0;
                        pos      <= 5'd0;
                        feat_idx <= 9'd0;
                        state    <= S_CLEAR;
                    end
                end

                S_CLEAR: begin
                    ch       <= 4'd0;
                    pos      <= 5'd0;
                    feat_idx <= 9'd0;
                    state    <= S_MAC;
                end

                S_MAC: begin
                    if (pos == 5'd24) begin
                        pos <= 5'd0;
                        if (ch == 4'd15) begin
                            ch       <= 4'd0;
                            feat_idx <= 9'd0;
                            state    <= S_DONE;
                        end else begin
                            ch       <= ch + 4'd1;
                            feat_idx <= feat_idx + 9'd1;
                        end
                    end else begin
                        pos      <= pos + 5'd1;
                        feat_idx <= feat_idx + 9'd1;
                    end
                end

                S_DONE: begin
                    scores_out      <= biased_scores;
                    predicted_digit <= argmax_idx;
                    done            <= 1'b1;
                    state           <= S_IDLE;
                end

                default: state <= S_IDLE;
            endcase
        end
    end

endmodule
