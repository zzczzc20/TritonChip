//==============================================================================
// tnca_selcopy -- one private copy of the operand fetch's response select (R42 clk3v, tnca_core CLKFIX2 bit 17 SELREP)
//
//     o = a & ~(b & ~c)        of_arrive_rsp[k] = of_acc_q[k] & ~(pf_tag[k] & ~adv_q)
//
// Instantiated with dont_touch, once per vector lane and source, so that the select of the 512-bit operand mux is not one net of 1026 loads.
//==============================================================================
`default_nettype none
module tnca_selcopy (
    input  wire a,
    input  wire b,
    input  wire c,
    output wire o
);
    assign o = a & ~(b & ~c);
endmodule
`default_nettype wire
