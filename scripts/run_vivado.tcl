# Automated Vivado Non-Project Flow for Tiny CNN Accelerator
# Run with: vivado -mode batch -source scripts/run_vivado.tcl

set part_name "xc7z020clg400-1"
set top_mod   "tiny_cnn_top"
set out_dir   "reports/vivado"
file mkdir $out_dir

# Read SystemVerilog RTL
read_verilog -sv {
    rtl/common/mac_lane.sv
    rtl/common/mac_array.sv
    rtl/common/relu.sv
    rtl/common/requantize.sv
    rtl/conv/conv1_engine.sv
    rtl/pooling/maxpool2x2.sv
    rtl/conv/conv2_engine.sv
    rtl/dense/argmax.sv
    rtl/dense/dense_engine.sv
    rtl/top/tiny_cnn_top.sv
}

# Read timing constraints
read_xdc constraints/tiny_cnn_xc7z020.xdc

# Synthesis
synth_design -top $top_mod -part$part_name
report_utilization -file $out_dir/post_synth_util.rpt
report_timing_summary -file $out_dir/post_synth_timing.rpt

# Implementation (Optimize, Place, Route)
opt_design
place_design
phys_opt_design
route_design

# Post-route reports (Timing, Area, Power)
report_utilization    -file $out_dir/post_route_util.rpt
report_timing_summary -file $out_dir/post_route_timing.rpt
report_power          -file $out_dir/post_route_power.rpt
write_checkpoint -force $out_dir/tiny_cnn_routed.dcp

puts "Vivado synthesis and implementation complete. Reports saved to $out_dir/"
