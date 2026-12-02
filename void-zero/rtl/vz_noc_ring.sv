// VOID ZERO RTL — NoC: unidirectional ring with N nodes, one flit per link per cycle.
// Flit (FW bits): [FW-1 -: 4] destination node, [FW-5 -: 4] source node, rest = payload (opaque to the ring).
// Per node and cycle: a flit arriving for this node is ejected if the node accepts it (ej_ready); otherwise it keeps
// travelling round the ring (deflection, nothing is ever dropped). Through traffic has priority over injection; a node
// may inject only into a free slot (inj_ready). Latency: 1 cycle per hop. Ordering between one source and one
// destination is preserved as long as the destination accepts every flit when it first arrives.
module vz_noc_ring #(
    parameter int N  = 5,
    parameter int FW = 556
) (
    input  logic                 clk,
    input  logic                 rst_n,
    input  logic [N-1:0]         inj_valid,
    input  logic [N*FW-1:0]      inj_flit,      // node i at [i*FW +: FW]
    output logic [N-1:0]         inj_ready,
    output logic [N-1:0]         ej_valid,
    output logic [N*FW-1:0]      ej_flit,
    input  logic [N-1:0]         ej_ready
);
    logic [N-1:0]         link_v;
    logic [N*FW-1:0]      link;

    genvar i;
    generate
        for (i = 0; i < N; i++) begin : node
            localparam int P = (i + N - 1) % N;          // upstream neighbour
            logic mine, pass;
            assign mine         = link_v[P] && (32'(link[P*FW + FW - 4 +: 4]) == 32'(i));
            assign ej_valid[i]  = mine;
            assign ej_flit[i*FW +: FW] = link[P*FW +: FW];
            assign inj_ready[i] = !link_v[P] || (mine && ej_ready[i]);
            assign pass         = link_v[P] && !(mine && ej_ready[i]);
            always_ff @(posedge clk or negedge rst_n) begin
                if (!rst_n) begin
                    link_v[i] <= 1'b0;
                    link[i*FW +: FW] <= '0;
                end else begin
                    link_v[i] <= pass || (inj_valid[i] && inj_ready[i]);
                    link[i*FW +: FW] <= pass ? link[P*FW +: FW] : inj_flit[i*FW +: FW];
                end
            end
        end
    endgenerate
endmodule
