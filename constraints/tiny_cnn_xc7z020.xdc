# 100 MHz system clock constraint (10.0 ns period)
create_clock -period 10.000 -name sys_clk [get_ports clk]

# Input/Output delay constraints (20% of clock period)
set_input_delay -clock sys_clk -max 2.000 [get_ports {rst_n start pixel_valid {pixel_in[*]}}]
set_input_delay -clock sys_clk -min 0.500 [get_ports {rst_n start pixel_valid {pixel_in[*]}}]
set_output_delay -clock sys_clk -max 2.000 [get_ports {pixel_ready busy done {predicted_digit[*]} prediction_valid}]
set_output_delay -clock sys_clk -min 0.500 [get_ports {pixel_ready busy done {predicted_digit[*]} prediction_valid}]

create_clock -period 20.000 -name sys_clk [get_ports clk]
set_input_delay -clock sys_clk -max 2.000 [get_ports {start pixel_valid {pixel_in[*]}}]
set_input_delay -clock sys_clk -min 0.500 [get_ports {start pixel_valid {pixel_in[*]}}]
set_output_delay -clock sys_clk -max 2.000 [get_ports {pixel_ready busy done {predicted_digit[*]} prediction_valid}]
set_output_delay -clock sys_clk -min 0.500 [get_ports {pixel_ready busy done {predicted_digit[*]} prediction_valid}]
set_false_path -from [get_ports rst_n]
create_clock -period 10.000 -name sys_clk [get_ports clk]
