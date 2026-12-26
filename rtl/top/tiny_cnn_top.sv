`timescale 1ns/1ps

module tiny_cnn_top (
    input  logic       clk,
    input  logic       rst_n,
    input  logic       start,

    // Streaming pixel input interface (784 UINT8 pixels)
    input  logic       pixel_valid,
    input  logic [7:0] pixel_in,
    output logic       pixel_ready,

    // Status & classification output
    output logic       busy,
    output logic       done,
    output logic [3:0] predicted_digit,
    output logic       prediction_valid
);

    // -------------------------------------------------------------------------
    // On-chip feature-map buffers
    // -------------------------------------------------------------------------
    logic [7:0]   img_buf   [0:783]; // 28x28 x 1ch  (784 B)
    logic [63:0]  conv1_buf [0:675]; // 26x26 x 8ch  (5,408 B)
    logic [63:0]  pool1_buf [0:168]; // 13x13 x 8ch  (1,352 B)
    logic [127:0] conv2_buf [0:120]; // 11x11 x 16ch (1,936 B)
    logic [127:0] pool2_buf [0:24];  //  5x5  x 16ch (400 B)

    // -------------------------------------------------------------------------
    // Top-level FSM
    // -------------------------------------------------------------------------
    typedef enum logic [2:0] {
        S_IDLE       = 3'd0,
        S_LOAD_IMAGE = 3'd1,
        S_CONV1      = 3'd2,
        S_POOL1      = 3'd3,
        S_CONV2      = 3'd4,
        S_POOL2      = 3'd5,
        S_DENSE      = 3'd6
    } state_t;

    state_t     state;
    logic [9:0] load_idx;

    // Layer start/done/busy handshakes
    logic conv1_start, conv1_busy, conv1_done;
    logic pool1_start, pool1_busy, pool1_done;
    logic conv2_start, conv2_busy, conv2_done;
    logic pool2_start, pool2_busy, pool2_done;
    logic dense_start, dense_busy, dense_done;

    // Layer memory interfaces
    logic [9:0]   conv1_in_addr;
    logic         conv1_out_valid;
    logic [4:0]   conv1_out_row, conv1_out_col;
    logic [63:0]  conv1_out_data;

    logic [9:0]   pool1_in_addr;
    logic         pool1_out_valid;
    logic [4:0]   pool1_out_row, pool1_out_col;
    logic [63:0]  pool1_out_data;

    logic [7:0]   conv2_in_addr;
    logic         conv2_out_valid;
    logic [4:0]   conv2_out_row, conv2_out_col;
    logic [127:0] conv2_out_data;

    logic [9:0]   pool2_in_addr;
    logic         pool2_out_valid;
    logic [4:0]   pool2_out_row, pool2_out_col;
    logic [127:0] pool2_out_data;

    logic [4:0]   dense_in_addr;
    logic [319:0] dense_scores_unused;
    logic [3:0]   dense_digit;

    // -------------------------------------------------------------------------
    // Sub-module instantiations
    // -------------------------------------------------------------------------
    conv1_engine u_conv1 (
        .clk       (clk),
        .rst_n     (rst_n),
        .start     (conv1_start),
        .in_addr   (conv1_in_addr),
        .in_data   (img_buf[conv1_in_addr]),
        .out_valid (conv1_out_valid),
        .out_row   (conv1_out_row),
        .out_col   (conv1_out_col),
        .out_data  (conv1_out_data),
        .busy      (conv1_busy),
        .done      (conv1_done)
    );

    maxpool2x2 #(
        .CHANNELS (8),
        .IN_H     (26),
        .IN_W     (26)
    ) u_pool1 (
        .clk       (clk),
        .rst_n     (rst_n),
        .start     (pool1_start),
        .in_addr   (pool1_in_addr),
        .in_data   (conv1_buf[pool1_in_addr]),
        .out_valid (pool1_out_valid),
        .out_row   (pool1_out_row),
        .out_col   (pool1_out_col),
        .out_data  (pool1_out_data),
        .busy      (pool1_busy),
        .done      (pool1_done)
    );

    conv2_engine u_conv2 (
        .clk       (clk),
        .rst_n     (rst_n),
        .start     (conv2_start),
        .in_addr   (conv2_in_addr),
        .in_data   (pool1_buf[conv2_in_addr]),
        .out_valid (conv2_out_valid),
        .out_row   (conv2_out_row),
        .out_col   (conv2_out_col),
        .out_data  (conv2_out_data),
        .busy      (conv2_busy),
        .done      (conv2_done)
    );

    maxpool2x2 #(
        .CHANNELS (16),
        .IN_H     (11),
        .IN_W     (11)
    ) u_pool2 (
        .clk       (clk),
        .rst_n     (rst_n),
        .start     (pool2_start),
        .in_addr   (pool2_in_addr),
        .in_data   (conv2_buf[pool2_in_addr[6:0]]),
        .out_valid (pool2_out_valid),
        .out_row   (pool2_out_row),
        .out_col   (pool2_out_col),
        .out_data  (pool2_out_data),
        .busy      (pool2_busy),
        .done      (pool2_done)
    );

    dense_engine u_dense (
        .clk             (clk),
        .rst_n           (rst_n),
        .start           (dense_start),
        .in_addr         (dense_in_addr),
        .in_data         (pool2_buf[dense_in_addr]),
        .scores_out      (dense_scores_unused),
        .predicted_digit (dense_digit),
        .busy            (dense_busy),
        .done            (dense_done)
    );

    // -------------------------------------------------------------------------
    // Feature-map buffer writes
    // -------------------------------------------------------------------------
    always_ff @(posedge clk) begin
        if (state == S_LOAD_IMAGE && pixel_valid)
            img_buf[load_idx] <= pixel_in;

        if (conv1_out_valid)
            conv1_buf[conv1_out_row * 26 + conv1_out_col] <= conv1_out_data;

        if (pool1_out_valid)
            pool1_buf[pool1_out_row * 13 + pool1_out_col] <= pool1_out_data;

        if (conv2_out_valid)
            conv2_buf[conv2_out_row * 11 + conv2_out_col] <= conv2_out_data;

        if (pool2_out_valid)
            pool2_buf[pool2_out_row * 5 + pool2_out_col]  <= pool2_out_data;
    end

    // -------------------------------------------------------------------------
    // Main controller FSM
    // -------------------------------------------------------------------------
    assign pixel_ready = (state == S_LOAD_IMAGE);
    assign busy        = (state != S_IDLE);

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state            <= S_IDLE;
            load_idx         <= 10'd0;
            conv1_start      <= 1'b0;
            pool1_start      <= 1'b0;
            conv2_start      <= 1'b0;
            pool2_start      <= 1'b0;
            dense_start      <= 1'b0;
            done             <= 1'b0;
            predicted_digit  <= 4'd0;
            prediction_valid <= 1'b0;
        end else begin
            conv1_start <= 1'b0;
            pool1_start <= 1'b0;
            conv2_start <= 1'b0;
            pool2_start <= 1'b0;
            dense_start <= 1'b0;
            done        <= 1'b0;

            case (state)
                S_IDLE: begin
                    if (start) begin
                        load_idx         <= 10'd0;
                        prediction_valid <= 1'b0;
                        state            <= S_LOAD_IMAGE;
                    end
                end

                S_LOAD_IMAGE: begin
                    if (pixel_valid) begin
                        if (load_idx == 10'd783) begin
                            load_idx    <= 10'd0;
                            conv1_start <= 1'b1;
                            state       <= S_CONV1;
                        end else begin
                            load_idx <= load_idx + 10'd1;
                        end
                    end
                end

                S_CONV1: begin
                    if (conv1_done) begin
                        pool1_start <= 1'b1;
                        state       <= S_POOL1;
                    end
                end

                S_POOL1: begin
                    if (pool1_done) begin
                        conv2_start <= 1'b1;
                        state       <= S_CONV2;
                    end
                end

                S_CONV2: begin
                    if (conv2_done) begin
                        pool2_start <= 1'b1;
                        state       <= S_POOL2;
                    end
                end

                S_POOL2: begin
                    if (pool2_done) begin
                        dense_start <= 1'b1;
                        state       <= S_DENSE;
                    end
                end

                S_DENSE: begin
                    if (dense_done) begin
                        predicted_digit  <= dense_digit;
                        prediction_valid <= 1'b1;
                        done             <= 1'b1;
                        state            <= S_IDLE;
                    end
                end

                default: state <= S_IDLE;
            endcase
        end
    end

endmodule
