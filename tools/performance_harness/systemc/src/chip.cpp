#include <cstdio>
// Native event-driven execution of compiled TNCA machine words. No RTL runtime.
//
// Every instruction word is decoded once into an `Inst` (the classifier mode
// prints that decision for the opcode inventory) and executed against the
// architectural state of ISA v0.1 with the RTL as the semantic authority.
// Anything the executor does not implement is refused explicitly; it is never
// executed as a no-op. All latencies come from the configuration and are
// UNCALIBRATED hypotheses. Not a complete-chip qualification.
#include "../include/tnca_model.hpp"
#include "../include/tnca_numeric.hpp"
#include "../include/tnca_sfu.hpp"
#include "../include/tnca_vector_ops.hpp"
#include "../include/tnca_matrix_ops.hpp"
#include "../include/tnca_barrier_model.hpp"
#include "../include/tnca_tensor_engine.hpp"
#include "../include/tnca_timeline_memory.hpp"
#include "tnca_isa_generated.hpp"
#include <cerrno>
#include <cmath>
#include <csignal>
#include <cstring>
#include <deque>
#include <functional>
#include <unordered_map>
#include <unistd.h>
#include <chrono>
#include <fcntl.h>
#include <sys/wait.h>
#include <sys/prctl.h>
#ifdef TNCA_HAVE_RAMULATOR2
#include "tnca_dram_bridge.hpp"
#endif

namespace trapcode {constexpr unsigned illegal=1,descriptor=4,barrier=5,resource=6,user=0x40;}
enum Status : unsigned {STATUS_OK=0,STATUS_FAULT=1,STATUS_TIMEOUT=2,STATUS_REFUSED=3};
struct DeadlineExpired {};

static bool compare(u64 a,u64 b,unsigned cc,unsigned bits=64){
    auto sa=bits==64?std::int64_t(a):std::int64_t(std::int32_t(a));
    auto sb=bits==64?std::int64_t(b):std::int64_t(std::int32_t(b));
    switch(cc){case 0:return a==b;case 1:return a!=b;case 2:return sa<sb;case 3:return sa<=sb;
        case 4:return sa>sb;case 5:return sa>=sb;case 6:return a<b;case 7:return a<=b;
        case 8:return a>b;case 9:return a>=b;default:throw std::runtime_error("uncovered comparison condition");}
}
static u64 alu(unsigned f,u64 a,u64 b,unsigned bits,unsigned cc){
    const u64 mask=bits==64?UINT64_MAX:0xffffffffULL;a&=mask;b&=mask;
    auto sa=bits==64?std::int64_t(a):std::int64_t(std::int32_t(a));
    auto sb=bits==64?std::int64_t(b):std::int64_t(std::int32_t(b));
    switch(f){case 0:return a;case 1:return (a+b)&mask;case 2:return (a-b)&mask;case 3:return (a*b)&mask;
        case 4:return bits==64?tnca_numeric::multiply_high(a,b,true):(u64(std::int64_t(std::int32_t(a))*std::int64_t(std::int32_t(b)))>>32)&mask;
        case 5:return bits==64?tnca_numeric::multiply_high(a,b,false):(a*b)>>32;
        case 8:return a&b;case 9:return a|b;case 10:return a^b;case 11:return a&~b;
        case 12:return (a<<(b&(bits-1)))&mask;case 13:return a>>(b&(bits-1));
        case 14:return u64(sa>>(b&(bits-1)))&mask;
        case 16:return sa<sb?a:b;case 17:return sa>sb?a:b;case 18:return std::min(a,b);case 19:return std::max(a,b);
        case 20:return bits==64?(a?unsigned(__builtin_clzll(a)):64):(a?unsigned(__builtin_clz(unsigned(a))):32);
        case 21:return unsigned(__builtin_popcountll(a));case 22:return u64(std::int64_t(std::int32_t(a)));
        case 23:return a&0xffffffffULL;case 24:return compare(a,b,cc,bits);
        default:throw std::runtime_error("uncovered ALU operation "+std::to_string(f));}
}
static unsigned immediate_alu(unsigned func){return func==32?1:func==33?2:func==34?3:func-32;}
static bool zero_extended_immediate(unsigned func){return func==40 || func==41 || func==42 || func==44 || func==45 || func==46;}

//==============================================================================
// Decode once: legality, register-class checks and the executor's verdict.
//==============================================================================
enum class K : std::uint8_t {Refused,Illegal,Nop,Special,Salu,Branch,Yield,Trap,Exit,Lsu,Atomic,Fence,Vint,Vfp,Cvt,
    Pred,Shuffle,Extract,Insert,Reduce,Sfu,Desc,Xfer,Prefetch,Barrier,MZero,Mma,AVread,ARow,AZero,Count};
static const char* kind_name(K k){
    static const char* names[]={"refused","illegal","nop","special","salu","branch","yield","trap","exit","lsu","atomic",
        "fence","vint","vfp","cvt","pred","shuffle","extract","insert","reduce","sfu","desc","xfer","prefetch","barrier",
        "m_zero","mma","a_vread","a_row","a_zero"};
    return names[unsigned(k)];
}
struct Inst {
    u64 word=0;unsigned opcode=0,major=0,func=0,d=0,a=0,b=0,c=0,pred=0,mod=0,imm=0;bool invert=false;u64 simm=0;
    K kind=K::Refused;std::string why;
};
static const char* timing_class(const Inst& i){
    switch(i.kind){
        case K::Nop:case K::Branch:case K::Yield:case K::Exit:return "issue";
        case K::Special:return "issue+scalar_latency";
        case K::Salu:return (i.func==3 || i.func==4 || i.func==5 || i.func==34)?"issue+scalar_mul_latency":"issue+scalar_latency";
        case K::Trap:return "issue+fault";
        case K::Lsu:return "issue+lsu_slots+noc+nuca+hbm(+load_latency)";
        case K::Atomic:return "issue+lsu_slots+noc+home_slice_rmw";
        case K::Fence:return "issue+own_scoreboard_drain";
        case K::Vint:return (i.func==24 || i.func==56)?"issue+compare_latency":"issue+vector_int_latency";
        case K::Vfp:return i.func==24?"issue+compare_latency":"issue+vector_fp_latency";
        case K::Cvt:return "issue+convert_latency";
        case K::Pred:return "issue+predicate_latency";
        case K::Shuffle:case K::Extract:case K::Insert:return "issue+shuffle_latency";
        case K::Reduce:return i.func>=8?"issue+fp_reduction_latency":"issue+reduction_latency";
        case K::Sfu:return "issue+sfu_occupancy+sfu_latency";
        case K::Desc:return "issue+tensor_engine_admission(+descriptor_snapshot_via_noc_nuca)";
        case K::Xfer:return "issue+tensor_engine(dma_units,noc,nuca,hbm)+barrier_completion";
        case K::Prefetch:return "issue(hint_dropped)";
        case K::Barrier:return "issue+barrier_latency+event_wake";
        case K::MZero:case K::AZero:case K::ARow:return "issue+matrix_engine_occupancy";
        case K::Mma:return "issue+matrix_engine_occupancy+barrier_completion";
        case K::AVread:return "issue+matrix_engine_free+acc_read_latency";
        default:return "none";
    }
}
static Inst decode(u64 w){
    Inst i;i.word=w;i.major=unsigned(w>>56);i.func=unsigned(w>>48)&255;i.d=unsigned(w>>40)&255;i.a=unsigned(w>>32)&255;
    i.b=unsigned(w>>24)&255;i.c=unsigned(w>>16)&255;i.pred=unsigned(w>>12)&15;i.invert=(w>>10)&1;i.mod=unsigned(w)&1023;
    i.imm=(i.b<<8)|i.c;i.simm=u64(std::int64_t(std::int16_t(i.imm)));i.opcode=(i.major<<8)|i.func;
    auto illegal=[&](const std::string& why){i.kind=K::Illegal;i.why="ILLEGAL_INSTRUCTION: "+why;return i;};
    auto refuse=[&](const std::string& why){i.kind=K::Refused;i.why="unimplemented: "+why;return i;};
    auto as=[&](K k){i.kind=k;return i;};
    if(!isa::defined(i.opcode))return illegal("undefined ISA opcode");
    if((w>>11)&1)return illegal("extension word bit (none in v0.1)");
    if(!isa::maskable(i.opcode) && (i.pred || i.invert))return illegal("predicate on unmaskable instruction");
    const unsigned m=i.mod,f=i.func;
    auto vregs=[&](std::initializer_list<unsigned> r){for(unsigned x:r)if(x>=64)return false;return true;};
    switch(i.major){
    case 0:
        if(f==0)return (i.d|i.a|i.b|i.c|m)?illegal("nop fields"):as(K::Nop);
        if(f==1)return i.d>=64?illegal("scalar index"):as(K::Special);
        return illegal("s.wrspecial: v0.1 defines no writable special register");
    case 1:{
        bool imm_form=f>=32,unary=f==0 || f==20 || f==21 || f==22 || f==23;
        if(i.d>=64 || (f<64 && i.a>=64) || (!imm_form && !unary && i.b>=64) || (f==25 && i.c>=64))return illegal("scalar index");
        if(f>=64 && i.a)return illegal("mov-wide source field");
        if((f==24 || f==56) && (m&15)>9)return illegal("integer condition code");
        if(f>=64 && f<=66 && m>3)return illegal("lsl modifier");
        return as(K::Salu);}
    case 2:
        if(f==16)return as(K::Yield);
        if(f==24)return as(K::Trap);
        if(f==31)return as(K::Exit);
        if(((f==1 || f==2 || f==4 || f==9) && i.a>=64) || (f==8 && i.d>=64))return illegal("scalar index");
        return as(K::Branch);
    case 16:
        if((f==24 || f==56)){if(i.d>=16)return illegal("predicate destination");if((m&15)>9)return illegal("integer condition code");
            if(!vregs({i.a}) || (f==24 && i.b>=64))return illegal("vector index");
            return as(K::Vint);}
        if(f==26){if(i.a>=64 || i.d>=64)return illegal("register index");return as(K::Vint);}
        if(f==27 || f==64)return i.d>=64?illegal("vector index"):as(K::Vint);
        if(!vregs({i.d,i.a}) || (!(f>=32 && f<=63) && f!=0 && f!=20 && f!=21 && i.b>=64))return illegal("vector index");
        return as(K::Vint);
    case 17:
        if(!vregs({i.a}) || (f!=20 && f!=21 && i.b>=64) || ((f==6 || f==7) && i.c>=64))return illegal("vector index");
        if(f==24){if(i.d>=16)return illegal("predicate destination");unsigned cc=m&15;
            if(m>>4 || (cc>5 && cc<10) || cc>11)return illegal("floating condition code");
            return as(K::Vfp);}
        if(i.d>=64)return illegal("vector index");
        if(f<=7)return (m&~0x100U)?illegal("FP modifier"):as(K::Vfp);
        if(f==16 || f==17)return (m>2)?illegal("FP min/max mode"):as(K::Vfp);
        return m?illegal("FP modifier"):as(K::Vfp);
    case 18:
        if(!vregs({i.d,i.a}))return illegal("vector index");
        if(f==4)return ((m>>6) || (m&7)>4 || ((m>>3)&7)>4)?illegal("conversion format"):as(K::Cvt);
        if(f<2)return m?illegal("conversion modifier"):as(K::Cvt);
        if(f<=3)return m>3?illegal("conversion rounding mode"):as(K::Cvt);
        return illegal("reserved conversion");
    case 19:
        if(!((i.a<16 || f==19) && (f>=16 || (i.d<16 && i.b<16))))return illegal("predicate index");
        if(f==19 && (i.a>=64 || i.d>=16))return illegal("register index");
        if(f>=16 && f!=19 && i.d>=64)return illegal("scalar index");
        return as(K::Pred);
    case 20:
        if(f==8){if(i.d>=64 || i.a>=64 || (m>>4))return illegal("extract fields");return as(K::Extract);}
        if(f==9){if(i.d>=64 || i.a>=64 || (m>>4))return illegal("insert fields");return as(K::Insert);}
        if(!vregs({i.d,i.a}) || i.b>=64)return illegal("register index");
        return as(K::Shuffle);
    case 21:
        if((m&~1U) || i.a>=64 || i.d>=64)return illegal("reduction fields");
        return as(K::Reduce);
    case 22:
        if(m || !vregs({i.d,i.a}))return illegal("SFU fields");
        return as(K::Sfu);
    case 32:{
        if((m&7)>3 || (m>>6) || ((m>>4)&3)==3)return illegal("reserved memory modifiers");
        bool vector=f>=16;
        if(vector && (m&7)==3)return illegal("vector access width");
        if(i.a>=64 || (vector?i.d>=64:i.d>=64))return illegal("register index");
        if((f==32 || f==40) && i.b>=64)return illegal("index vector");
        return as(K::Lsu);}
    case 33:
        if(((m>>5)&3)==3)return illegal("reserved atomic scope");
        if(((m>>5)&3)==2)return illegal("system scope without CAPABILITY0.SYSTEM_ATOMICS");
        if(f==32)return (m&~0x78U)?illegal("fence modifier"):as(K::Fence);
        if((m&7)!=2 && (m&7)!=3)return illegal("atomic size");
        if(m>>7)return illegal("atomic modifier");
        return refuse("device-scope atomics (not used by the frozen suites; old-value width/extension not yet verified against rtl/core/tnca_lsu.v)");
    case 48:
        if(m)return illegal("descriptor/window modifier");
        if((f==0 || f==2) && i.d>=16)return illegal("descriptor index");
        if((f==16 || f==17) && i.d>=32)return illegal("window index");
        if(f==0 && i.a>=64)return illegal("scalar index");
        return as(K::Desc);
    case 49:
        if((m&~0x2fU) || (m&7)>3 || ((m&8) && f!=0))return illegal("transfer encoding");
        if(f==16)return as(K::Prefetch);
        if(i.b>=63 || i.c>=64)return illegal("transfer coordinate/token register");
        if(i.d>=32 || i.a>=16)return illegal("window/descriptor index");
        return as(K::Xfer);
    case 64:
        if(f==0)return (i.d>=16 || i.a || i.b || i.c || m)?illegal("m.zero fields"):as(K::MZero);
        if(f==4){ // m.mmv.dp.async: mod[1:0] group count 1/2/4 or 3 (stream), {mod[4],mod[9:7]} x chunk
            if((m&3)==3 && (i.b<1 || i.b>8))return illegal("streamed MMV.DP activation register count");
            if(i.d>=16 || i.c>=64)return illegal("MMV accumulator/token register");
            return as(K::Mma);
        }
        if(f==3){ // m.mma.f32.async (ISA sec 9C.5): only mod[4] (source-free) is meaningful
            if(m&~16U)return illegal("reserved MMA.F32 modifier");
            if(i.d>=16 || i.c>=64 || ((m&16) && (i.c&63)==63))return illegal("MMA accumulator/token register");
            return as(K::Mma);
        }
        if(f==2){ // m.mma.dp.async (ISA sec 9C.4): mod[6:5] is the B format, mod[9:7] reserved
            if((m&3)==3 || (m>>7))return illegal("reserved MMA.DP K/modifier");
            if(i.d>=16 || i.c>=64 || ((m&16) && (i.c&63)==63))return illegal("MMA accumulator/token register");
            return as(K::Mma);
        }
        if(f!=1)return illegal("reserved MATRIX function");
        if((m&3)==3 || (m>>5))return illegal("reserved MMA K/modifier");
        if(i.d>=16 || i.c>=64 || ((m&16) && (i.c&63)==63))return illegal("MMA accumulator/token register");
        return as(K::Mma);
    case 65:
        if(f==0)return (i.d>=64 || i.a>=16 || i.b>=64 || m)?illegal("a.vread fields"):as(K::AVread);
        if(f==8)return (i.d>=16 || m)?illegal("a.zero fields"):as(K::AZero);
        if(i.d>=16 || i.a>=64 || i.b>=64 || i.c>=64 || m)return illegal("accumulator row fields");
        return as(K::ARow);
    case 80:
        if(m)return illegal("barrier modifier");
        if(f==0 && i.d>=32)return illegal("barrier index");
        if((f==1 || f==2 || f==5) && i.a>=32)return illegal("barrier index");
        return as(K::Barrier);
    default:return refuse("instruction group major="+std::to_string(i.major));
    }
}

// Instruction words decoded once per address. Host writes overlapping a
// cached word invalidate the whole cache (code changes only on module load).
struct CodeCache {
    std::function<u64(u64)> read_word;
    std::unordered_map<u64,Inst> decoded;u64 lo=UINT64_MAX,hi=0;
    const Inst& at(u64 pc){
        auto it=decoded.find(pc);
        if(it!=decoded.end())return it->second;
        lo=std::min(lo,pc);hi=std::max(hi,pc+8);
        return decoded.emplace(pc,decode(read_word(pc))).first->second;
    }
    void invalidate(u64 a,u64 n){if(a<hi && a+n>lo){decoded.clear();lo=UINT64_MAX;hi=0;}}
};

//==============================================================================
// Execution state
//==============================================================================
struct Frame {
    std::shared_ptr<PhysicalRegisters> physical;
    unsigned vbase=0;
    std::array<u64,64> s{};std::array<PhysicalRegisters::Vector,64> v{};
    std::array<unsigned,16> p{};
    std::array<sc_time,64> sr{};std::array<sc_time,64> vr{};std::array<sc_time,16> pr{};
    u64 pc=0,arg=0,retired=0;unsigned px=0,py=0,pz=0,nx=1,ny=1,nz=1,role=0,role_count=1;
    bool sliced=false;unsigned slice_id=0,slice_k=2;
    sc_time fetch_ready=SC_ZERO_TIME; // core_pipeline: refetch after a taken branch
    sc_time ahead=SC_ZERO_TIME;       // time_quantum: this context's local time - simulation time
    sc_time r_slot=SC_ZERO_TIME;bool has_r_slot=false; // tl_stall_front: the X slot a stall in R ended on
    Frame(std::shared_ptr<PhysicalRegisters> bank,unsigned base):physical(std::move(bank)),vbase(base){require(base<=192,"vector mapping overflow");p[0]=65535;}
};
// One program's launch on one core: the role mask's context bits, RPAIR
// (bit 28) and RSLICE (bit 31, log2 slices in bits 30:29; 0 means every
// context, RCTX_W = 2) exactly as tb/device/tnca_device.v hands them over.
struct Launch {
    u64 pc=0,arg=0;unsigned px=0,py=0,pz=0,nx=1,ny=1,nz=1,roles=1;bool pair=false,slice=false;unsigned slice_k=2;
    static Launch from_mask(u64 mask){
        Launch l;l.roles=unsigned(mask&15);l.pair=(mask>>28)&1;l.slice=(mask>>31)&1;
        unsigned k=unsigned(mask>>29)&3;l.slice_k=k?k:2;
        require(l.roles && !(mask&0x0ffffff0ULL) && mask<=0xffffffffULL,"role mask outside four contexts and slice flags");
        return l;
    }
};
struct Outcome {unsigned status=STATUS_OK,code=0;u64 pc=0,retired=0;std::string why;};

#include "platform.inc"
struct CycleCore;
struct Core : sc_module {
    std::unique_ptr<CycleCore> cyc;   // core_model=1: the cycle-level core (cycle_core.inc)
    // Core trace (align/README.md section 2), the validation path's view of
    // this core: the platform's CoreTrace (platform.inc) decides the file.
    CoreTrace core_trace;u64 trace_tag=0;
    void trace_open(){
        core_trace.open(x,id);if(!core_trace)return;
        tensor.trace_beat=[this](u64 at,bool store,u64 addr,unsigned be,u64 data,u64 when,u64 got){
            const u64 tag=16|(trace_tag++<<5);core_trace.Q(at,store,addr,be,tag,data);core_trace.P(when,tag,got);};
    }
    ~Core(){core_trace.close(x.now());}
    tlm_utils::simple_initiator_socket<Core> memory;
    Context& x;unsigned id;CodeCache& code;sc_time cycle;Resource issue;Limit lsu;sc_time sfu_available=SC_ZERO_TIME;
    // tl_fp_fold=1 (tnca_core.v red_busy_next): after an FP reduction reaches X an
    // ordinary FP op waits tl_fp_fold_fp_wait cycles and the next reduction or SFU
    // pass tl_fp_fold_next; a reduction or SFU pass also waits for the FP ops in
    // flight (one completion port, the FMA array's operands).
    bool fold=false;u64 t_fold_fp=14,t_fold_next=16;sc_time fold_fp_free=SC_ZERO_TIME,fold_next_free=SC_ZERO_TIME,fp_busy_until=SC_ZERO_TIME;
    std::array<BarrierModel,32> barriers;
    TensorEngine tensor;Pool beats;
    std::shared_ptr<PhysicalRegisters> vrf=std::make_shared<PhysicalRegisters>();
    using Row=std::array<std::uint32_t,16>;
    std::array<std::array<Row,16>,16> acc{};
    sc_time mtx_free=SC_ZERO_TIME;unsigned mtx_role=0;
    // Timeline path (memory_model=1): the core's single memory port (LSU and
    // transfer engine share it, tnca_mem_mux.v), LSU instructions in flight
    // (LSU_INFLIGHT) and each context's outstanding accesses.
    TimelineMemory* tm=nullptr;Timeline port;std::vector<u64> lsu_inflight;std::array<u64,4> role_lsu_done{};
    // Program-scope fault and deadline state.
    bool aborting=false;Outcome fault;sc_time deadline=SC_ZERO_TIME;
    // Timing constants (configuration, uncalibrated).
    u64 t_issue,t_scalar,t_mul,t_vint,t_vfp,t_cvt,t_cmp,t_pred,t_shuf,t_red,t_fred,t_sfu_occ,t_sfu,t_load,t_bar,t_acc,
        t_rf,t_mac,t_mac_unbuf,t_pipe,t_done,t_zero,t_row,t_launch;bool abuf;
    // What-if packed MMA (m.mma.dp, hypothetical; Config optional keys):
    // G consecutive k per lane per step, timing only (numerics stay per-K).
    u64 dp_g16=1,dp_g8=1;bool dp_pf=false;u64* c_dp=nullptr;
    // m.mma.dp.async (ISA sec 9C.4). Profile keys, default off: mtx_dp (the
    // CAPABILITY0.MATRIX_DP bit), mtx_dp_extra_latency (cycles added to the
    // pipeline of a dp command over m.mma's; the shared MAC lane's reported
    // latency is +1 or +2), mtx_dp_prefetch (the next step's B register is read
    // under the current step's MACs).
    bool mdp=false,mdp_pf=false,mf32=false,mmv_on=false,mstream_on=false;u64 mdp_extra=1;u64 *c_mdp=nullptr,*c_mdp_steps=nullptr;
    // Counter slots bound once.
    u64 *c_instr,*c_sfu_queue,*c_sleep,*c_dep_wait,*c_mtx_wait,*c_mtx_busy,*c_mtx_cmds,*c_mma,*c_lsu_wait,*c_arrive_wait,
        *c_fence_wait,*c_programs_issued,*c_programs_completed;
    std::array<u64,unsigned(K::Count)> class_counts{};
    std::array<u64*,4> c_role_issued{},c_role_completed{};
    // Debugging only: TNCA_MODEL_ITRACE=<file> writes core 0's launches and
    // the cycle each instruction leaves execute, in the align trace's L/I/E
    // records (tools/performance_harness/align/README.md sec 2).
    static std::FILE* itrace(){static std::FILE* f=[](){const char* p=std::getenv("TNCA_MODEL_ITRACE");return p?std::fopen(p,"w"):nullptr;}();return f;}
    bool tracing=false;sc_time issue_time;std::string lsu_key;u64 t_lsu_slots=2,t_beat_slots=8;
    // core_pipeline=1: the RTL's single in-order pipeline (tnca_core.v).
    bool pipe=false;u64 t_branch,t_park,n_banks,t_bank,t_lsu_setup,t_vload_extra,t_lsu_complete,t_lsu_wb,t_fcmp,t_shuf_s,t_red_vec,t_fred_vec;
    bool vrf_pf=false,r_reads=false;u64 last_issue=0;
    // Default: the two load/store units of tnca_lsu_pair. Optional
    // tl_lsu_units is an exploratory replication hypothesis, not built RTL.
    // A unit is free once its
    // last response is back (+lsu_complete_cycles); the second unit takes
    // an access only after the first has sent all of its beats.
    struct LsuUnit {u64 free=0,drained=0;};std::vector<LsuUnit> units;
    // tl_hybrid_lsu=1: R41's HYBRID_LSU (tnca_lsu_hybrid.v). `units` are then
    // the word path's LSU_INFLIGHT units (tl_word_units); line_inflight holds
    // the completions of line-path accesses (tl_line_slots slots); mem_next
    // is the earliest cycle the next memory instruction may reach X.
    bool hybrid=false;u64 t_mem_gap=3,t_line_slots=64,t_word_setup=3,mem_next=0;std::vector<u64> line_inflight;
    u64 *c_line_acc=nullptr,*c_word_acc=nullptr,*c_mode_wait=nullptr,*c_slot_wait=nullptr,*c_gap_wait=nullptr;
    std::vector<u64> steals; // LSU completions taking the one writeback port
    unsigned holds=0;sc_event unhold; // a fence/arrive held in R freezes every context
    // tl_stall_front=1 (tnca_core.v stall_front): a stall in R other than a
    // register hazard (LSU or SFU busy, bank rounds, fold) holds the whole
    // front end, so no other context issues until it ends -- also not one
    // whose slot was reserved before the stall began. The latest freeze
    // interval [frz_from, frz_until) is kept; issue_slot retakes a slot that
    // falls inside it. Contexts then reach R again in the order they asked.
    bool stall_front=false;sc_time frz_from=SC_ZERO_TIME,frz_until=SC_ZERO_TIME;u64* c_front=nullptr;
    unsigned away=0; // contexts parked on a register or asleep on a barrier: none of them is in D
    // Slots reserved and not yet reached, per context: a stall in R displaces
    // those inside it, and they take the first slots after it in the order
    // they held (they were ahead of any context that asks during the stall).
    std::array<sc_time,4> pend_slot{};std::array<bool,4> pend{};sc_time displaced_next=SC_ZERO_TIME;
    void front_hold(const Frame& f,sc_time from,sc_time until){
        if(from<frz_until){frz_until=std::max(frz_until,until);}else {frz_from=from;frz_until=until;displaced_next=until;}
        unsigned n=0;for(unsigned r=0;r<4;++r)if(r!=f.role && pend[r] && pend_slot[r]>=frz_from && pend_slot[r]<frz_until)++n;
        displaced_next=std::max(displaced_next,frz_until);
        issue.available=std::max(issue.available,displaced_next+issue_time*double(n));
    }
    // time_quantum > 0: conservative lookahead. A context whose next wait
    // ends before any other pending activity of the simulation (and within
    // the quantum) skips it and runs on at a local time ahead of the
    // simulation time: nothing else can happen in between, so the order of
    // every action is unchanged. It waits for real when another process is
    // due first, and synchronises before it touches state that other
    // processes wait on (engines, barriers, transfer commands, exit).
    u64 quantum=0;sc_time quantum_t;unsigned untimed_burst=0;
    u64 *c_freeze,*c_park,*c_bank,*c_branch;
    std::string key(const std::string& s)const{return "core_"+std::to_string(id)+"_"+s;}
    Core(sc_module_name n,Context& ctx,unsigned i,CodeCache& cc):sc_module(n),memory("memory"),x(ctx),id(i),code(cc),
        cycle(ctx.cycles(1)),lsu(unsigned(ctx.c.get("lsu_slots"))),
        tensor("tensor",ctx,i,[this](u64 token){verify_async_token(token);},[this](u64 token,bool error){complete_async(token,error);}),
        beats(unsigned(ctx.c.get("lsu_beat_slots"))){
        trace_open();
        auto g=[&](const char* k){return x.c.get(k);};
        t_issue=g("issue_cycles");t_scalar=g("scalar_latency");t_mul=g("scalar_mul_latency");t_vint=g("vector_int_latency");
        t_vfp=g("vector_fp_latency");t_cvt=g("convert_latency");t_cmp=g("compare_latency");t_pred=g("predicate_latency");
        t_shuf=g("shuffle_latency");t_red=g("reduction_latency");t_fred=g("fp_reduction_latency");t_sfu_occ=g("sfu_occupancy");
        t_sfu=g("sfu_latency");t_load=g("load_latency");t_bar=g("barrier_latency");t_acc=g("acc_read_latency");
        t_rf=g("mtx_rf_read_cycles");t_mac=g("mtx_mac_cycles");t_mac_unbuf=g("mtx_mac_unbuffered_cycles");t_pipe=g("mtx_pipe_cycles");
        t_done=g("mtx_complete_cycles");t_zero=g("mtx_zero_cycles");t_row=g("mtx_row_cycles");t_launch=g("launch_cycles");abuf=g("mtx_abuf")!=0;
        dp_g16=x.c.get_or("mtx_dp_group_16",1);dp_g8=x.c.get_or("mtx_dp_group_8",1);dp_pf=x.c.get_or("mtx_dp_b_prefetch",0)!=0;
        mdp=x.c.get_or("mtx_dp",0)!=0;mdp_pf=x.c.get_or("mtx_dp_prefetch",0)!=0;mdp_extra=x.c.get_or("mtx_dp_extra_latency",1);
        mf32=x.c.get_or("mtx_f32",0)!=0;mmv_on=x.c.get_or("mtx_mv",0)!=0;mstream_on=x.c.get_or("dma_matrix_stream",0)!=0;
        if(mdp){c_mdp=&x.counts[key("matrix_dp_commands")];c_mdp_steps=&x.counts[key("matrix_dp_lane_group_ops")];}
        // Bound only when a what-if key is active, so default counters are unchanged.
        if(dp_g16>1 || dp_g8>1 || dp_pf)c_dp=&x.counts[key("matrix_dp_whatif_commands")];
        issue_time=x.cycles(t_issue);lsu_key=key("lsu");t_lsu_slots=g("lsu_slots");t_beat_slots=g("lsu_beat_slots");
        units.resize(x.c.get_or("tl_lsu_units",2));
        hybrid=x.c.get_or("tl_hybrid_lsu",0)!=0;
        if(hybrid){
            units.assign(x.c.get_or("tl_word_units",1),LsuUnit{});
            t_line_slots=x.c.get_or("tl_line_slots",64);t_mem_gap=x.c.get_or("tl_mem_issue_gap",3);
            t_word_setup=x.c.get_or("tl_word_setup_cycles",3);
            c_line_acc=&x.counts[key("lsu_line_accesses")];c_word_acc=&x.counts[key("lsu_word_accesses")];
            c_mode_wait=&x.counts[key("lsu_mode_wait_cycles")];c_slot_wait=&x.counts[key("lsu_line_slot_wait_cycles")];
            c_gap_wait=&x.counts[key("lsu_issue_gap_wait_cycles")];
        }
        pipe=g("core_pipeline")!=0;t_branch=g("branch_taken_cycles");t_park=g("park_refetch_cycles");n_banks=g("vrf_banks");
        t_bank=g("vrf_bank_conflict_cycles");t_lsu_setup=g("lsu_setup_cycles");t_vload_extra=g("lsu_vector_load_extra");
        t_lsu_complete=g("lsu_complete_cycles");t_lsu_wb=g("lsu_writeback_cycles");t_fcmp=g("fp_compare_latency");
        t_shuf_s=g("shuffle_scalar_latency");t_red_vec=g("reduction_vector_extra");t_fred_vec=g("fp_reduction_vector_extra");
        vrf_pf=g("vrf_prefetch")!=0;quantum=g("time_quantum");quantum_t=x.cycles(quantum);
        stall_front=x.c.get_or("tl_stall_front",0)!=0;if(stall_front)c_front=&x.counts[key("stall_front_wait_cycles")];
        fold=x.c.get_or("tl_fp_fold",0)!=0;t_fold_fp=x.c.get_or("tl_fp_fold_fp_wait",14);t_fold_next=x.c.get_or("tl_fp_fold_next",16);
        c_freeze=&x.counts[key("pipeline_freeze_cycles")];c_park=&x.counts[key("context_park_cycles")];
        c_bank=&x.counts[key("vrf_bank_conflict_cycles")];c_branch=&x.counts[key("branch_refetch_cycles")];
        port.service=&x.counts[key("memory_port_service_cycles")];port.queue=&x.counts[key("memory_port_queue_cycles")];
        issue.bind(x,key("issue"));
        c_instr=&x.counts[key("instructions")];c_sfu_queue=&x.counts[key("sfu_queue_cycles")];c_sleep=&x.counts[key("barrier_sleep_cycles")];
        c_dep_wait=&x.counts[key("dependency_wait_cycles")];c_mtx_wait=&x.counts[key("matrix_engine_wait_cycles")];
        c_mtx_busy=&x.counts[key("matrix_engine_busy_cycles")];c_mtx_cmds=&x.counts[key("matrix_engine_commands")];
        c_mma=&x.counts[key("mma_commands")];c_lsu_wait=&x.counts[key("lsu_wait_cycles")];c_arrive_wait=&x.counts[key("arrive_drain_cycles")];
        c_fence_wait=&x.counts[key("fence_drain_cycles")];
        c_programs_issued=&x.counts[key("programs_issued")];c_programs_completed=&x.counts[key("programs_completed")];
        for(unsigned r=0;r<4;++r){c_role_issued[r]=&x.counts[key("role_"+std::to_string(r)+"_issued")];c_role_completed[r]=&x.counts[key("role_"+std::to_string(r)+"_completed")];}
        tracing=x.monitor_mode=="trace";
        start_roles();start_completions();
        if(ctx.c.v.count("core_model") && ctx.c.get("core_model")==1)cycle_core_attach();
    }
    void cycle_core_attach();
    Outcome cycle_program(const Launch& l);
    u64 cycles_of(sc_time t)const{return x.to_cycles(t);}
    void verify_async_token(u64 token){
        unsigned index=unsigned(token&65535);arch(index<32,trapcode::barrier,"BARRIER_FAULT: asynchronous token index");
        auto& barrier=barriers[index];
        arch(!barrier.error && barrier.armed && barrier.epoch==(token>>16) && barrier.operations>0,trapcode::barrier,"BARRIER_FAULT: asynchronous command generation/count");
    }
    void complete_async(u64 token,bool error){
        unsigned index=unsigned(token&65535);require(index<32,"asynchronous token index");
        if(error){barriers[index].invalidate();return;}
        if(barriers[index].error)return; // the launch has faulted; the fault is what is reported
        require(barriers[index].epoch==(token>>16),"BARRIER_FAULT: command completed in a different generation");
        barriers[index].complete();
    }
    void ready(sc_time t){if(x.functional)return;auto now=sc_time_stamp();if(t>now){*c_dep_wait+=cycles_of(t-now);wait(t-now);}}
    sc_time lt(const Frame& f)const{return sc_time_stamp()+f.ahead;}
    u64 lnow(const Frame& f)const{return x.to_cycles(lt(f));}
    void sync(Frame& f){if(f.ahead!=SC_ZERO_TIME){sc_time d=f.ahead;f.ahead=SC_ZERO_TIME;wait(d);}}
    // Advance this context to time t.
    void go(Frame& f,sc_time t){
        if(x.functional)return;
        sc_time now=sc_time_stamp();
        if(!quantum){if(t>now)wait(t-now);return;}
        if(t<=now+f.ahead)return;
        if(t-now<quantum_t && t-now<sc_time_to_pending_activity()){f.ahead=t-now;return;}
        f.ahead=SC_ZERO_TIME;wait(t-now);
    }
    void ready(Frame& f,sc_time t){auto now=lt(f);if(t>now){*c_dep_wait+=cycles_of(t-now);go(f,t);}}
    // A register hazard parks the context while others run; it refetches
    // park_refetch_cycles after the wake (tnca_core.v rp_go/rctx_wake).
    void hazard(Frame& f,sc_time t){
        auto now=lt(f);if(t<=now)return;
        if(stall_front && pipe && role_remaining>1){
            // rp_go needs another context's instruction in D. With every other
            // context parked or asleep D stays empty while R is held, so this
            // one does not give way: it holds R (a freeze), and contexts woken
            // meanwhile wait behind it.
            if(away+1>=role_remaining){freeze(f,t);return;}
            *c_park+=t_park;t+=x.cycles(t_park);*c_dep_wait+=cycles_of(t-now);
            ++away;go(f,t);--away;
            if(lt(f)>=frz_from && lt(f)<frz_until)go(f,frz_until);
            return;
        }
        if(pipe && role_remaining>1){*c_park+=t_park;t+=x.cycles(t_park);}
        *c_dep_wait+=cycles_of(t-now);go(f,t);
    }
    // A stall that does not switch contexts freezes the shared pipeline.
    void freeze(Frame& f,sc_time t){
        auto now=lt(f);if(t<=now)return;
        if(x.functional)return;
        if(pipe){issue.available=std::max(issue.available,t);*c_freeze+=cycles_of(t-now);
            if(stall_front)front_hold(f,now,t);}
        go(f,t);
    }
    // tl_stall_front: the SFU this instruction needs is busy (tnca_core.v
    // stall_fpu, r_is_sfu && red_busy_next), so it waits in R, every context
    // behind it, and enters X the cycle the unit admits it. Asked before the
    // issue slot, as R asks. (The LSU's waits stay in its own code: there the
    // model reserves the access when it issues, see the hybrid LSU below.)
    void r_stage(Frame& f,const Inst& in){
        if(x.functional || in.kind!=K::Sfu)return;
        u64 r=x.to_cycles(fold?std::max(sfu_available,std::max(fold_next_free,fp_busy_until)):sfu_available);
        u64 now=lnow(f);if(r<=now)return;
        sc_time t=x.cycles(r),until=t+issue_time;
        front_hold(f,lt(f),until);*c_freeze+=r-now;
        go(f,t);f.has_r_slot=true;f.r_slot=t;
    }
    void issue_slot(Frame& f){
        if(x.functional){if(++untimed_burst>=4096){untimed_burst=0;wait(SC_ZERO_TIME);}return;} // let spinning peers run
        if(f.has_r_slot){f.has_r_slot=false;*issue.service+=t_issue;issue.available=std::max(issue.available,f.r_slot+issue_time);go(f,f.r_slot+issue_time);return;}
        if(!quantum){issue.use(x,issue_time,t_issue);return;}
        sc_time t=lt(f),begin=std::max(issue.available,t);
        *issue.service+=t_issue;*issue.queue+=cycles_of(begin-t);
        issue.available=begin+issue_time;
        if(stall_front){pend[f.role]=true;pend_slot[f.role]=begin;}
        go(f,begin+issue_time);
        while(stall_front && begin>=frz_from && begin<frz_until){
            // Reserved before another context's stall began, inside it: R was
            // held. Take the next of the slots kept for the displaced.
            sc_time again=std::max(displaced_next,frz_until);displaced_next=again+issue_time;
            issue.available=std::max(issue.available,displaced_next);
            *c_front+=cycles_of(again-begin);*issue.queue+=cycles_of(again-begin);
            begin=again;pend_slot[f.role]=begin;go(f,begin+issue_time);
        }
        pend[f.role]=false;
    }
    // A stall of unknown length that does not switch (fence, arrive): the
    // other contexts cannot issue until it ends.
    template<class F> void hold(F&& body){
        if(!pipe){body();return;}
        auto t=sc_time_stamp();++holds;
        try{body();}catch(...){if(--holds==0)unhold.notify(SC_ZERO_TIME);throw;}
        if(--holds==0)unhold.notify(SC_ZERO_TIME);
        *c_freeze+=cycles_of(sc_time_stamp()-t);
    }
    u64 lsu_idle()const{
        u64 m=0;
        for(auto v:lsu_inflight)m=std::max(m,v);
        for(auto v:line_inflight)m=std::max(m,v);
        for(auto& u:units)m=std::max(m,u.free);
        return m;
    }
    // RSLICE (tnca_core.v): an index the instruction names gets the slice
    // number ORed into its top bits -- accumulators (ACC_W 4), barriers
    // (BAR_W 5), descriptors and windows (DESC_W 4).
    static unsigned sliced(const Frame& f,unsigned index,unsigned width){return f.sliced?(index|(f.slice_id<<(width-f.slice_k))):index;}
    u64 token_of(const Frame& f,u64 token){
        unsigned index=unsigned(token&65535);arch(index<32,trapcode::barrier,"BARRIER_FAULT: token index");
        return (token&~u64(65535))|sliced(f,index,5);
    }
    void publish(Frame& f,unsigned index,unsigned mask,u64 latency){
        require(index<64,"logical vector register exceeds role allocation");
        f.vr[index]=lt(f)+x.cycles(x.functional?0:latency);
        f.physical->write(f.vbase+index,mask,f.vr[index],f.v[index]);
    }
    u64 word(u64 address,bool store,u64 data,unsigned be,u64 instruction){
        if(!store)be=255; // NUCA returns the complete aligned word; LSU extracts bytes.
        Request ext;ext.id=instruction;ext.core=id;ext.op=store?1:0;ext.be=be;
        std::array<unsigned char,8> bytes{},enables{};
        for(unsigned b=0;b<8;++b){bytes[b]=static_cast<unsigned char>(data>>(b*8));enables[b]=be&(1<<b)?255:0;}
        tlm::tlm_generic_payload tx;tx.set_address(address);tx.set_command(store?tlm::TLM_WRITE_COMMAND:tlm::TLM_READ_COMMAND);
        tx.set_data_ptr(bytes.data());tx.set_data_length(8);tx.set_streaming_width(8);
        tx.set_byte_enable_ptr(enables.data());tx.set_byte_enable_length(8);tx.set_extension(&ext);
        sc_time delay=SC_ZERO_TIME;const u64 tag=trace_tag++;
        if(core_trace)core_trace.Q(x.now(),store,address,be,tag,data);
        memory->b_transport(tx,delay);tx.clear_extension<Request>();
        require(tx.is_response_ok() && delay==SC_ZERO_TIME,"core memory transport failed");
        u64 result=0;for(unsigned b=0;b<8;++b)result|=u64(bytes[b])<<(b*8);
        if(core_trace)core_trace.P(x.now(),tag,result);
        return result;
    }
    u64 special(unsigned spec,const Frame& f){
        switch(spec){case 0:return f.px;case 1:return f.py;case 2:return f.pz;case 4:return f.nx;case 5:return f.ny;case 6:return f.nz;
            case 8:return f.role;case 9:return f.role_count;case 10:return id;case 11:return x.c.cores();case 12:return 16;case 13:return 64;
            case 14:return 5;case 15:return 16;case 16:return lnow(f);case 17:return f.retired;case 18:return 32;case 19:return 32;
            case 20:return 16;case 21:return 256;case 32:return f.arg;case 48:return 1;
            case 49:return 0x9efULL|(mdp?0x1000ULL:0ULL); // VECTOR_FP32|SFU|GATHER|ATOM_DEV|MATRIX_F16|MATRIX_BF16|TENSOR_DMA|MBARRIER|MATRIX_FP8
            case 64:case 65:return 0; // the faulting context stops; no surviving reader in this model
            default:return 0;}        // ISA sec 5.1: unimplemented ids read 0
    }
    void drain_own(Frame& f){
        for(auto& t:f.sr)ready(f,t);
        for(auto& t:f.vr)ready(f,t);
        for(auto& t:f.pr)ready(f,t);
        if(tm && role_lsu_done[f.role]>lnow(f))ready(f,x.cycles(role_lsu_done[f.role]));
        f.physical->commit(lt(f));
    }
    //--------------------------------------------------------------------------
    // Matrix engine: one command at a time, core-wide (tnca_matrix.v). Every
    // matrix-FU instruction, a.vread included, waits for it to be free.
    //--------------------------------------------------------------------------
    void engine_wait(){if(x.functional)return;auto now=sc_time_stamp();if(mtx_free>now){*c_mtx_wait+=cycles_of(mtx_free-now);wait(mtx_free-now);}}
    void engine_start(const Frame& f,u64 busy){if(x.functional)busy=0;mtx_free=sc_time_stamp()+x.cycles(busy);mtx_role=f.role;*c_mtx_busy+=busy;++*c_mtx_cmds;}
    void mma(Frame& f,const Inst& in){
        sync(f);
        const bool dp=in.func==2;
        if(dp && !mdp)throw ArchFault(trapcode::illegal,"ILLEGAL_INSTRUCTION: m.mma.dp.async without CAPABILITY0.MATRIX_DP at pc "+std::to_string(f.pc));
        unsigned slot=sliced(f,in.d,4),K=16U<<(in.mod&3),dt=(in.mod>>2)&3,bytes=tnca_matrix_ops::element_bytes(dt);
        const unsigned dtb=dp?(in.mod>>5)&3:dt;
        bool source_free=in.mod&16;
        u64 token=token_of(f,f.s[in.c]),sf_token=source_free?token_of(f,f.s[(in.c+1)&63]):0;
        unsigned a_regs=tnca_matrix_ops::fragment_registers(16,K,dt),b_regs=tnca_matrix_ops::fragment_registers(K,16,dtb);
        // The RTL reads fragments without a scoreboard (tnca_decoder.v: "no read
        // port and no dependency"). The model waits for this context's own
        // in-flight vector writes to land before reading them at issue.
        for(unsigned r=0;r<a_regs;++r)if(in.a+r<64)ready(f.vr[in.a+r]);
        for(unsigned r=0;r<b_regs;++r)if(in.b+r<64)ready(f.vr[in.b+r]);
        ready(f.sr[in.c]);if(source_free)ready(f.sr[(in.c+1)&63]);
        engine_wait();
        verify_async_token(token);if(source_free)verify_async_token(sf_token);
        std::vector<PhysicalRegisters::Vector> A(a_regs),B(b_regs);
        for(unsigned r=0;r<a_regs;++r){unsigned p=f.vbase+in.a+r;require(p<256,"MMA A fragment beyond the physical file");A[r]=f.physical->read(p,sc_time_stamp());}
        for(unsigned r=0;r<b_regs;++r){unsigned p=f.vbase+in.b+r;require(p<256,"MMA B fragment beyond the physical file");B[r]=f.physical->read(p,sc_time_stamp());}
        {static const bool mlog=std::getenv("TLM_DEBUG_MMA_LOG")!=nullptr;
         if(mlog){u64 ha=1469598103934665603ULL,hb=ha;for(auto& v:A)for(auto w:v)ha=(ha^w)*1099511628211ULL;for(auto& v:B)for(auto w:v)hb=(hb^w)*1099511628211ULL;
            std::fprintf(stderr,"MMA core %u role %u t %llu a %u b %u ha %016llx hb %016llx\n",id,f.role,(unsigned long long)x.now(),in.a,in.b,(unsigned long long)ha,(unsigned long long)hb);
            for(unsigned r=0;r<b_regs;++r){std::fprintf(stderr,"MMAB %u:",r);for(auto w:B[r])std::fprintf(stderr," %08x",w);std::fprintf(stderr,"\n");}
            std::fprintf(stderr,"MMAPENDING %zu\n",f.physical->pending.size());for(auto& w:f.physical->pending)std::fprintf(stderr,"  pend idx %u mask %x due %llu\n",w.index,w.mask,(unsigned long long)x.to_cycles(w.due));}}
        if(dp)tnca_matrix_ops::mma_dp(acc[slot],A,B,K,dt,dtb);
        else tnca_matrix_ops::mma(acc[slot],A,B,K,dt);
        bool buffered=abuf && (bytes==1?K!=64:K==16);
        u64 sweep=(buffered?a_regs*t_rf:0)+K*(t_rf+16*(buffered?t_mac:t_mac_unbuf));
        unsigned dp_g=unsigned(bytes==1?dp_g8:dp_g16);
        if(!dp && (dp_g>1 || dp_pf)){
            // WHAT-IF timing only (not built, numerics unchanged): K/G steps,
            // one 64-byte B register read per step, B[k..k+G-1][0..15];
            // with prefetch only the first step's read is exposed. The A term
            // and the per-MAC cost (buffered or not) are unchanged.
            u64 steps=K/dp_g,mac=16*(buffered?t_mac:t_mac_unbuf);
            sweep=(buffered?a_regs*t_rf:0)+(dp_pf?t_rf+steps*mac:steps*(t_rf+mac));
            ++*c_dp;
        }
        u64 busy=sweep+t_pipe+1+t_done;
        if(dp){
            // Grouped steps: K/G steps, each reads one 64-byte B register (G
            // consecutive k of all 16 columns, 32 bits per lane) and sweeps
            // the 16 A rows through the shared MAC lane; the group size is
            // decided by the two operand formats alone (sec 9C.4).
            unsigned g=tnca_matrix_dp::group_size(tnca_matrix_ops::format_of(dt),tnca_matrix_ops::format_of(dtb));
            u64 steps=K/g,mac=16*(buffered?t_mac:t_mac_unbuf);
            sweep=(buffered?a_regs*t_rf:0)+(mdp_pf?t_rf+steps*mac:steps*(t_rf+mac));
            busy=sweep+t_pipe+mdp_extra+1+t_done;
            ++*c_mdp;*c_mdp_steps+=steps*256;
        }
        engine_start(f,busy);++*c_mma;
        sc_time free_at=sc_time_stamp()+x.cycles(x.functional?0:sweep),done_at=mtx_free;
        if(source_free)completions.push_back({free_at,sf_token});
        completions.push_back({done_at,token});
        completion_added.notify(SC_ZERO_TIME);
    }
    // The engine runs one command at a time, so its source-free and result
    // events are produced in time order: one persistent process signals them.
    std::deque<std::pair<sc_time,u64>> completions;sc_event completion_added,completions_drained;
    void start_completions(){
        sc_spawn([this](){for(;;){
            while(completions.empty())wait(completion_added);
            auto next=completions.front();
            if(next.first>sc_time_stamp()){wait(next.first-sc_time_stamp());continue;}
            completions.pop_front();complete_async(next.second,false);
            if(completions.empty())completions_drained.notify(SC_ZERO_TIME);
        }});
    }
    //--------------------------------------------------------------------------
    // Vector sources read from the same VRF bank (bank = register mod
    // vrf_banks with 64-aligned context bases) are read one per cycle.
    void bank_conflicts(Frame& f,const Inst& in){
        // Vector sources per tnca_decoder.v (o_va/vb/vc_en); a masked write
        // does not read its destination.
        unsigned srcs[3];unsigned n=0;auto add=[&](unsigned r){if(n<3)srcs[n++]=r;};
        const unsigned fn=in.func;
        switch(in.kind){
            case K::Vint:if(!(fn>=32 && fn<=63) && fn!=0 && fn!=20 && fn!=21 && fn!=26 && fn!=27 && fn!=64){add(in.a);add(in.b);}break;
            case K::Vfp:if(fn!=20 && fn!=21){add(in.a);add(in.b);if(fn==6 || fn==7)add(in.c);}break;
            case K::Shuffle:if(fn==3){add(in.a);add(in.b);}break;
            case K::Lsu:if(fn==40){add(in.b);add(in.d);}break;
            default:break;
        }
        u64 now=lnow(f);bool slot=vrf_pf && (!r_reads || now>last_issue+1);
        r_reads=false;
        if(n<2)return;
        unsigned count[8]={};unsigned worst=0;
        for(unsigned i=0;i<n;++i){unsigned bk=unsigned((f.vbase+srcs[i])%n_banks)&7;worst=std::max(worst,++count[bk]);}
        if(worst<2)return;
        // VRF_PREFETCH: D reads one cycle early when R is not using the
        // ports, so a second read of one bank costs nothing then.
        r_reads=true;u64 rounds=worst-1;if(slot)--rounds;
        if(rounds){u64 extra=rounds*t_bank;*c_bank+=extra;freeze(f,lt(f)+x.cycles(extra));}
    }
    void execute(Frame& f){
        const std::string role_key=key("role_"+std::to_string(f.role));
        for(;;){
            if(deadline!=SC_ZERO_TIME && lt(f)>deadline)throw DeadlineExpired{};
            const Inst& in=code.at(f.pc);
            if(in.kind==K::Illegal)throw ArchFault(trapcode::illegal,in.why+" at pc "+std::to_string(f.pc));
            if(in.kind==K::Refused)throw std::runtime_error("MODEL_REFUSED "+in.why+" (word "+std::to_string(in.word)+" at pc "+std::to_string(f.pc)+")");
            const unsigned d=in.d,a=in.a,b=in.b,c=in.c,func=in.func,mod=in.mod;u64 next=f.pc+8;auto begin=lt(f);
            auto rs=[&](unsigned r)->u64{hazard(f,f.sr[r]);return r?f.s[r]:0ULL;};
            auto ws=[&](unsigned r,u64 value,u64 latency){if(r){hazard(f,f.sr[r]);f.s[r]=value;f.sr[r]=lt(f)+x.cycles(latency);}};
            auto rv=[&](unsigned r){hazard(f,f.vr[r]);f.v[r]=f.physical->read(f.vbase+r,lt(f));};
            auto wp=[&](unsigned r,unsigned value,u64 latency){if(r){hazard(f,f.pr[r]);f.p[r]=value&65535;f.pr[r]=lt(f)+x.cycles(latency);}};
            unsigned mask=65535;
            if(pipe && f.fetch_ready>lt(f)){*c_branch+=cycles_of(f.fetch_ready-lt(f));go(f,f.fetch_ready);}
            if(in.major>=16){hazard(f,f.pr[in.pred]);mask=f.p[in.pred];if(in.invert)mask^=65535;}
            if(pipe){
                if(holds){sync(f);while(holds)wait(unhold);}
                if(t_bank)bank_conflicts(f,in);
                // An LSU completion uses the writeback port in place of an
                // issued instruction (tnca_core.v wb_steal).
                if(!steals.empty()){u64 now=lnow(f);
                    for(auto it=steals.begin();it!=steals.end();){
                        if(*it<=now){if(*it+1>=last_issue)issue.available=std::max(issue.available,lt(f))+x.cycles(t_lsu_wb);it=steals.erase(it);}
                        else ++it;
                    }}
            }
            if(pipe && stall_front)r_stage(f,in);
            // No cycle polling: issue and dependencies reserve their next event.
            issue_slot(f);
            if(pipe)last_issue=lnow(f);
            if(core_trace)core_trace.I(lnow(f),f.role,f.pc);
            ++class_counts[unsigned(in.kind)];
            switch(in.kind){
            case K::Exit:drain_own(f);sync(f);++f.retired;++*c_instr;
                if(id==0 && itrace())std::fprintf(itrace(),"I %llu %u %016llx\n",(unsigned long long)lnow(f),f.role,(unsigned long long)f.pc);
                return;
            case K::Nop:case K::Yield:case K::Prefetch:break; // t.prefetch: a hint, dropped (ISA sec 9E.3)
            case K::Trap:throw ArchFault(trapcode::user,"TRAP_USER: code "+std::to_string((a<<16)|(b<<8)|c));
            case K::Special:ws(d,special(mod,f),t_scalar);break;
            case K::Salu:{
                u64 value=0;
                if(func>=64 && func<=66){u64 val=u64(in.imm)<<(16*(mod&3));value=func==64?val:func==66?~val:(rs(d)&~(0xffffULL<<(16*(mod&3))))|val;}
                else if(func==25)value=rs(c)?rs(a):rs(b);
                else {
                    u64 left=rs(a),right=0;unsigned af=func;
                    if(func>=32 && func<=63){right=zero_extended_immediate(func)?in.imm:in.simm;af=immediate_alu(func);}
                    else if(func!=0 && func!=20 && func!=21 && func!=22 && func!=23)right=rs(b);
                    value=alu(af,left,right,64,mod&15);
                }
                ws(d,value,(func==3 || func==4 || func==5 || func==34)?t_mul:t_scalar);break;}
            case K::Branch:{
                auto off24=std::int32_t((unsigned(a)<<24)|(unsigned(b)<<16)|(unsigned(c)<<8))>>8;
                if(func==0)next=f.pc+u64(std::int64_t(off24)*8);
                else if(func==1 || func==2){bool test=rs(a)!=0;if(test==(func==1))next=f.pc+in.simm*8;}
                else if(func==4 || func==9)next=rs(a)&~7ULL;
                else if(func==8){ws(d,f.pc+8,1);next=f.pc+u64(std::int64_t(off24)*8);}
                else throw std::runtime_error("uncovered control operation");
                if(pipe && next!=f.pc+8 && !x.functional)f.fetch_ready=lt(f)+x.cycles(1+t_branch);
                break;}
            case K::Lsu:{
                bool store=func==8 || func==24 || func==40,vector=func>=16,gather=func>=32;
                unsigned size=1U<<(mod&7);
                u64 base=rs(a);if(!gather)base+=in.simm;
                if(vector){rv(d);if(gather)rv(b);}else if(store)rs(d);
                // A scalar access is lane 0 of the mask (tnca_lsu.v).
                unsigned active=vector?mask:(mask&1);
                if(!active)break;
                struct Part {unsigned lane,offset,bytes,shift;};
                if(tm && x.functional){
                    std::array<u64,16> values{};
                    for(unsigned lane=0;lane<(vector?16U:1U);++lane){
                        if(!(active&(1<<lane)))continue;
                        u64 address=base+(vector?(gather?u64(std::int64_t(std::int32_t(f.v[b][lane])))*size:lane*size):0);
                        x.c.address(address,size);u64 value=vector?f.v[d][lane]:f.s[d];unsigned done=0;
                        while(done<size){
                            u64 ap=address+done;unsigned off=unsigned(ap&7),n=std::min(size-done,8-off);
                            u64 data=0;unsigned be=0;
                            for(unsigned byte=0;byte<n;++byte){be|=1U<<(off+byte);data|=((value>>((done+byte)*8))&255)<<((off+byte)*8);}
                            u64 got=tm->access(ap&~7ULL,store,data,store?be:255);
                            if(!store){u64 pm=n==8?UINT64_MAX:((1ULL<<(n*8))-1);values[lane]|=((got>>(off*8))&pm)<<(done*8);}
                            done+=n;
                        }
                    }
                    if(!store){
                        for(unsigned lane=0;lane<(vector?16U:1U);++lane)if(active&(1<<lane)){
                            u64 value=values[lane];if((mod&8) && size<8 && (value&(1ULL<<(size*8-1))))value|=UINT64_MAX<<(size*8);
                            if(vector)f.v[d][lane]=std::uint32_t(value);else ws(d,value,0);
                        }
                        if(vector)publish(f,d,active,0);
                    }
                    break;
                }
                if(tm){
                    // Non-blocking LSU: at most lsu_slots instructions in flight
                    // core-wide; beats leave the core port one per cycle with at
                    // most lsu_beat_slots words outstanding; a load's
                    // destination is scoreboarded until its last word returns.
                    u64 now=lnow(f),gnow=x.now();unsigned unit_index=0;bool line_path=false;
                    if(pipe && hybrid){
                        // R41 HYBRID_LSU. One memory instruction reaches X at most
                        // every tl_mem_issue_gap cycles core-wide (x_mem_claim, then
                        // the landing register: tnca_core.v lsu_free_next). A vector,
                        // non-indexed access of elements <= 4 bytes whose 16 lanes lie
                        // in one 64-byte line below 2^33 takes the line path
                        // (tnca_lsu_line.v req_eligible): one request, one line slot
                        // until it completes. Anything else takes the word path: 8-byte
                        // requests on the LSU_INFLIGHT units, each held to completion.
                        // A path is entered only once the other is empty
                        // (tnca_lsu_hybrid.v mode switch). A wait holds R: every
                        // context of the core stalls.
                        line_path=vector && !gather && size<=4 && (base&63)+16*u64(size)<=64 && base<(1ULL<<33);
                        // Re-evaluated after every wait: another context of this core
                        // may have taken the issue gap, a word unit or line slots while
                        // this one waited (they all wake at the same free cycle).
                        for(;;){
                            u64 at=std::max(now,mem_next),gap=at,mode=at;
                            if(line_path){
                                for(auto& u:units)mode=std::max(mode,u.free);
                                at=mode;
                                std::vector<u64> live;for(auto v:line_inflight)if(v>at)live.push_back(v);
                                if(live.size()>=t_line_slots){
                                    std::nth_element(live.begin(),live.begin()+(live.size()-t_line_slots),live.end());
                                    u64 m=live[live.size()-t_line_slots];*c_slot_wait+=m-at;at=m;
                                }
                            }else{
                                for(auto v:line_inflight)mode=std::max(mode,v);
                                u64 best=UINT64_MAX;
                                for(unsigned i=0;i<units.size();++i){
                                    u64 a=std::max(mode,units[i].free);
                                    for(unsigned j=0;j<units.size();++j)if(j!=i)a=std::max(a,units[j].drained);
                                    if(a<best){best=a;unit_index=i;}
                                }
                                at=best;
                            }
                            *c_gap_wait+=gap-now;*c_mode_wait+=mode-gap;
                            if(at<=now)break;
                            *c_lsu_wait+=at-now;freeze(f,x.cycles(at));now=lnow(f);
                        }
                        if(line_path){
                            line_inflight.erase(std::remove_if(line_inflight.begin(),line_inflight.end(),[&](u64 v){return v<=now;}),line_inflight.end());
                            ++*c_line_acc;
                        }else{line_inflight.clear();++*c_word_acc;}
                        mem_next=now+t_mem_gap;
                    }else if(pipe){
                        // A busy unit holds the access in R: every context stalls.
                        u64 best=UINT64_MAX;
                        for(unsigned i=0;i<units.size();++i){
                            u64 at=std::max(now,units[i].free);
                            // The default pair shares one issuing port. V3 can
                            // explicitly give every unit an independent port.
                            if(x.c.get_or("tl_lsu_shared_issue",1))
                                for(unsigned j=0;j<units.size();++j)if(j!=i)at=std::max(at,units[j].drained);
                            if(at<best){best=at;unit_index=i;}
                        }
                        if(best>now){*c_lsu_wait+=best-now;freeze(f,x.cycles(best));now=lnow(f);}
                    }else{
                    auto prune=[&](){lsu_inflight.erase(std::remove_if(lsu_inflight.begin(),lsu_inflight.end(),[&](u64 v){return v<=now;}),lsu_inflight.end());};
                    prune();
                    if(lsu_inflight.size()>=t_lsu_slots){u64 m=*std::min_element(lsu_inflight.begin(),lsu_inflight.end());
                        *c_lsu_wait+=m-now;ready(f,x.cycles(m));now=lnow(f);prune();}
                    }
                    gnow=x.now();
                    std::array<u64,16> values{};std::vector<u64> window;
                    u64 t=pipe?now+1+(hybrid && !line_path?t_word_setup:t_lsu_setup):now,complete=now;
                    std::map<u64,std::pair<std::pair<u64,unsigned>,std::vector<Part>>> plan2;
                    for(unsigned lane=0;lane<(vector?16U:1U);++lane){
                        if(!(active&(1<<lane)))continue;
                        u64 address=base+(vector?(gather?u64(std::int64_t(std::int32_t(f.v[b][lane])))*size:lane*size):0);
                        x.c.address(address,size);u64 value=vector?f.v[d][lane]:f.s[d];unsigned done=0;
                        while(done<size){
                            u64 address_part=address+done;unsigned off=unsigned(address_part&7),n=std::min(size-done,8-off);
                            auto& beat=plan2[address_part&~7ULL];beat.second.push_back({lane,off,n,done*8});
                            for(unsigned byte=0;byte<n;++byte){
                                unsigned at=off+byte;beat.first.second|=1<<at;
                                beat.first.first=(beat.first.first&~(255ULL<<(at*8)))|(((value>>((done+byte)*8))&255)<<(at*8));
                            }done+=n;
                        }
                    }
                    // Group only addresses sharing one aligned hypothetical core
                    // beat. Each group still consumes a finite LSU slot, core
                    // issue slot, NoC capacity, home engine and outlet service.
                    // The hybrid LSU's word path sends 8-byte requests on the 512-bit
                    // port (tnca_word_line_adapter.v); its line path one line.
                    const u64 width=hybrid?(line_path?64:8):x.c.get_or("tl_core_beat_bytes",8);
                    for(auto it=plan2.begin();it!=plan2.end();){
                        auto end=it;u64 region=it->first&~(width-1);
                        std::vector<TimelineMemory::WideWord> words;
                        do{words.push_back({end->first,end->second.first.first,store?end->second.first.second:255,0});++end;}
                        while(end!=plan2.end() && (end->first&~(width-1))==region);
                        while(window.size()>=t_beat_slots){auto m=std::min_element(window.begin(),window.end());t=std::max(t,*m);window.erase(m);}
                        u64 at=port.reserve(t,1,gnow);t=at+1;
                        u64 when=width==8?tm->word(id,words[0].address,store,words[0].data,words[0].be,at,words[0].result):tm->wide(id,words,store,at);
                        if(core_trace && width==8){ // the timeline memory's beat: issued at `at`, answered at `when`
                            // (an exploratory wide beat, tl_core_beat_bytes>8, is not traced)
                            const u64 tag=trace_tag++;core_trace.Q(at,store,words[0].address,unsigned(store?words[0].be:255),tag,words[0].data);core_trace.P(when,tag,words[0].result);}
                        window.push_back(when);complete=std::max(complete,when);
                        unsigned wi=0;
                        for(;it!=end;++it,++wi)if(!store)for(auto& part:it->second.second){
                            u64 part_mask=part.bytes==8?UINT64_MAX:((1ULL<<(part.bytes*8))-1);
                            values[part.lane]|=((words[wi].result>>(part.offset*8))&part_mask)<<part.shift;
                        }
                    }
                    if(pipe && hybrid){
                        static const bool lsu_log=std::getenv("TNCA_MODEL_LSU_LOG")!=nullptr; // debugging only
                        if(lsu_log)std::fprintf(stderr,"LSU core %u x %llu %s %s addr %llx req %llu done %llu\n",id,(unsigned long long)now,
                            line_path?"line":"word",store?"st":"ld",(unsigned long long)base,(unsigned long long)(t-1),(unsigned long long)complete);
                        // A line slot frees when its completion leaves; a word unit is
                        // held until its completion is accepted. Loads and stores share
                        // the one completion register and the writeback port (wb_steal).
                        if(line_path)line_inflight.push_back(complete);
                        else{units[unit_index].drained=t;units[unit_index].free=complete+t_lsu_complete;}
                        if(t_lsu_wb)steals.push_back(complete+t_load-1);
                    }else if(pipe){units[unit_index].drained=t;units[unit_index].free=complete+t_lsu_complete;
                        if(t_lsu_wb && !store)steals.push_back(complete+t_load-1);}
                    else lsu_inflight.push_back(complete);
                    role_lsu_done[f.role]=std::max(role_lsu_done[f.role],complete);
                    if(!store){
                        u64 latency=complete-now+t_load+(pipe && vector?t_vload_extra:0);
                        for(unsigned lane=0;lane<(vector?16U:1U);++lane)if(active&(1<<lane)){
                            u64 value=values[lane];if((mod&8) && size<8 && (value&(1ULL<<(size*8-1))))value|=UINT64_MAX<<(size*8);
                            if(vector)f.v[d][lane]=std::uint32_t(value);else ws(d,value,latency);
                        }
                        if(vector)publish(f,d,active,latency);
                    }
                    break;
                }
                auto wait_start=sc_time_stamp();lsu.acquire(x,lsu_key);*c_lsu_wait+=cycles_of(sc_time_stamp()-wait_start);
                struct Beat {u64 data=0,value=0;unsigned enables=0;std::vector<Part> parts;};
                std::map<u64,Beat> plan;
                for(unsigned lane=0;lane<(vector?16U:1U);++lane){
                    if(!(active&(1<<lane)))continue;
                    u64 address=base+(vector?(gather?u64(std::int64_t(std::int32_t(f.v[b][lane])))*size:lane*size):0);
                    x.c.address(address,size);u64 value=vector?f.v[d][lane]:f.s[d];unsigned done=0;
                    while(done<size){
                        u64 address_part=address+done;unsigned off=unsigned(address_part&7),n=std::min(size-done,8-off);
                        auto& beat=plan[address_part&~7ULL];beat.parts.push_back({lane,off,n,done*8});
                        for(unsigned byte=0;byte<n;++byte){
                            unsigned at=off+byte;beat.enables|=1<<at;
                            beat.data=(beat.data&~(255ULL<<(at*8)))|(((value>>((done+byte)*8))&255)<<(at*8));
                        }done+=n;
                    }
                }
                unsigned pending=unsigned(plan.size());sc_event beat_done;u64 tag=f.retired;
                for(auto& beat:plan){
                    auto* entry=&beat;
                    beats.submit([this,entry,store,tag,&pending,&beat_done](){entry->second.value=word(entry->first,store,entry->second.data,entry->second.enables,tag);if(--pending==0)beat_done.notify(SC_ZERO_TIME);});
                }
                while(pending)wait(beat_done);
                if(!store){
                    std::array<u64,16> values{};
                    for(auto& beat:plan)for(auto& part:beat.second.parts){
                        u64 part_mask=part.bytes==8?UINT64_MAX:((1ULL<<(part.bytes*8))-1);
                        values[part.lane]|=((beat.second.value>>(part.offset*8))&part_mask)<<part.shift;
                    }
                    for(unsigned lane=0;lane<(vector?16U:1U);++lane)if(active&(1<<lane)){
                        u64 value=values[lane];if((mod&8) && size<8 && (value&(1ULL<<(size*8-1))))value|=UINT64_MAX<<(size*8);
                        if(vector)f.v[d][lane]=std::uint32_t(value);else ws(d,value,t_load);
                    }
                }
                if(vector && !store)publish(f,d,active,t_load);
                lsu.release();break;}
            case K::Fence:{sync(f);auto t=sc_time_stamp();
                hold([&]{drain_own(f);if(pipe)ready(f,x.cycles(lsu_idle()));sync(f);});
                *c_fence_wait+=cycles_of(sc_time_stamp()-t);break;}
            case K::Vint:{
                bool cmp=func==24 || func==56,immediate=func>=32 && func<=63;
                if(!cmp)rv(d);
                if(func!=64 && func!=27 && func!=26)rv(a);
                if(!immediate && func!=0 && func!=20 && func!=21 && func!=26 && func!=27 && func!=64)rv(b);
                unsigned comparison=0;u64 scalar=func==26?rs(a):0;
                for(unsigned lane=0;lane<16;++lane)if(func==25 || (mask&(1<<lane))){
                    u64 value=0;
                    if(func==27)value=lane;else if(func==26)value=scalar;else if(func==64)value=in.simm;
                    else if(func==25)value=(mask&(1<<lane))?f.v[a][lane]:f.v[b][lane];
                    else {u64 right=immediate?(zero_extended_immediate(func)?in.imm:in.simm):f.v[b][lane];
                        value=alu(immediate?immediate_alu(func):func,f.v[a][lane],right,32,mod&15);}
                    if(cmp){if(value)comparison|=1<<lane;}else f.v[d][lane]=std::uint32_t(value);
                }
                if(cmp)wp(d,comparison,t_cmp);
                else publish(f,d,func==25?65535:mask,t_vint);
                break;}
            case K::Vfp:{
                if(fold && pipe && !x.functional){freeze(f,fold_fp_free);fp_busy_until=std::max(fp_busy_until,lt(f)+x.cycles(t_vfp));}
                rv(a);if(func!=24)rv(d);
                if(func!=20 && func!=21)rv(b);
                if(func==6 || func==7)rv(c);
                unsigned comparison=0;
                for(unsigned lane=0;lane<16;++lane)if(mask&(1<<lane)){
                    if(func==24){if(tnca_vector_ops::vfp_compare(mod,f.v[a][lane],f.v[b][lane]))comparison|=1<<lane;}
                    else f.v[d][lane]=tnca_vector_ops::vfp(func,mod,f.v[a][lane],f.v[b][lane],(func==6 || func==7)?f.v[c][lane]:0);
                }
                if(func==24)wp(d,comparison,pipe?t_fcmp:t_cmp);
                else publish(f,d,mask,t_vfp);
                break;}
            case K::Cvt:{
                rv(a);rv(d);
                for(unsigned lane=0;lane<16;++lane)if(mask&(1<<lane))f.v[d][lane]=tnca_vector_ops::cvt(func,mod,f.v[a][lane]);
                publish(f,d,mask,t_cvt);break;}
            case K::Pred:{
                unsigned pa=0,pb=0;if(func!=19){ready(f,f.pr[a]);pa=f.p[a];}
                if(func==1 || func==2 || func==3 || func==5){ready(f,f.pr[b]);pb=f.p[b];}
                if(func>=16){
                    if(func==16)ws(d,pa!=0,t_pred);else if(func==17)ws(d,pa==65535,t_pred);
                    else if(func==18)ws(d,pa,t_pred);else if(func==19)wp(d,unsigned(rs(a)&65535),t_pred);
                    else if(func==20)ws(d,unsigned(__builtin_popcount(pa)),t_pred);else throw std::runtime_error("reserved predicate function");
                }else{
                    require(func<=5,"reserved predicate function");
                    unsigned value=func==0?pa:func==1?pa&pb:func==2?pa|pb:func==3?pa^pb:func==4?~pa:pa&~pb;
                    wp(d,value,t_pred);
                }
                break;}
            case K::Shuffle:{
                rv(a);rv(d);auto source=f.v[a];PhysicalRegisters::Vector indices{};unsigned shift=0;
                if(func==3){rv(b);indices=f.v[b];}else shift=unsigned(rs(b))&15;
                for(unsigned lane=0;lane<16;++lane)if(mask&(1<<lane)){
                    unsigned from=lane;
                    if(func==0)from=lane^shift;else if(func==1)from=lane>=shift?lane-shift:lane;
                    else if(func==2)from=lane+shift<16?lane+shift:lane;else if(func==3)from=indices[lane]&15;
                    else from=(lane+shift)&15;
                    f.v[d][lane]=source[from];
                }publish(f,d,mask,t_shuf);break;}
            case K::Extract:rv(a);ws(d,f.v[a][mod&15],pipe?t_shuf_s:t_shuf);break;
            case K::Insert:{rv(d);auto value=std::uint32_t(rs(a));if(mask&(1<<(mod&15)))f.v[d][mod&15]=value;publish(f,d,mask&(1<<(mod&15)),t_shuf);break;}
            case K::Reduce:{
                rv(a);
                if(fold && pipe && func>=8 && !x.functional){
                    freeze(f,std::max(fold_next_free,fp_busy_until));
                    fold_fp_free=lt(f)+x.cycles(t_fold_fp);fold_next_free=lt(f)+x.cycles(t_fold_next);
                }
                std::uint32_t reduced=tnca_vector_ops::reduce(func,f.v[a],mask);
                u64 latency=func>=8?t_fred:t_red;
                if(mod&1){if(pipe)latency+=func>=8?t_fred_vec:t_red_vec;rv(d);f.v[d].fill(reduced);publish(f,d,65535,latency);}
                else ws(d,reduced,latency);
                break;}
            case K::Sfu:{
                rv(a);rv(d);
                if(!x.functional){
                auto waiting=lt(f);
                if(pipe)freeze(f,fold?std::max(sfu_available,std::max(fold_next_free,fp_busy_until)):sfu_available);
                else ready(f,sfu_available);
                *c_sfu_queue+=cycles_of(lt(f)-waiting);
                sfu_available=lt(f)+x.cycles(t_sfu_occ);}
                for(unsigned lane=0;lane<16;++lane)if(mask&(1<<lane))f.v[d][lane]=tnca_sfu::evaluate(func,f.v[a][lane]);
                publish(f,d,mask,t_sfu);break;}
            case K::Desc:{
                unsigned slot=sliced(f,d,4);u64 address=func==0?rs(a):0;sync(f);
                tensor.configure(func,slot,address,in.imm);break;}
            case K::Xfer:{
                u64 token=token_of(f,rs(c));sync(f);
                tensor.issue(sliced(f,a,4),sliced(f,d,4),token,1U<<(mod&7),func==8,mod&32,mask!=0,f.physical,f.vbase,f.role,
                    [&](unsigned rank){
                        arch(b+rank<=64,trapcode::descriptor,"DESCRIPTOR_FAULT: coordinates exceed scalar file");
                        std::array<u64,5> coordinates{};for(unsigned dim=0;dim<rank;++dim)coordinates[dim]=rs(b+dim);sync(f);return coordinates;
                    },[&](unsigned base,unsigned length){
                        arch(base<64 && length<=64-base,trapcode::descriptor,"DESCRIPTOR_FAULT: transfer exceeds role mapping");
                        for(unsigned r=base;r<base+length;++r){ready(f.vr[r]);}
                        f.physical->commit(sc_time_stamp());
                    });
                break;}
            case K::Barrier:{
                if(func!=3 && func!=4)sync(f);
                if(func==0)barriers[sliced(f,d,5)].reset();
                else if(func==1){unsigned index=sliced(f,a,5);ws(d,barriers[index].arm(index,b,c),t_bar);}
                else if(func==2){
                    // ISA sec 9A.5 with RPAIR's precision (tnca_core.v stall_arrive):
                    // own register writes landed, own engine commands finished.
                    auto t=sc_time_stamp();
                    hold([&]{drain_own(f);if(pipe)ready(f,x.cycles(lsu_idle()));sync(f);
                        while(tensor.outstanding[f.role])wait(tensor.role_done);
                        if(mtx_role==f.role)engine_wait();});
                    *c_arrive_wait+=cycles_of(sc_time_stamp()-t);
                    barriers[sliced(f,a,5)].arrive();
                }else if(func==3 || func==4){
                    u64 token=token_of(f,rs(a));unsigned index=unsigned(token&65535);sync(f);
                    if(func==3)ws(d,barriers[index].test(token),t_bar);
                    else {auto sleep=sc_time_stamp();++away;barriers[index].sleep(token);--away;*c_sleep+=cycles_of(sc_time_stamp()-sleep);}
                }else if(func==5)barriers[sliced(f,a,5)].invalidate();
                else throw std::runtime_error("reserved barrier function");
                break;}
            case K::MZero:case K::AZero:{
                // m.zero and a.zero are both the engine's zero sweep (cmd_op 0):
                // whole rows, no lane mask (tnca_core.v mtx_cmd_op).
                sync(f);engine_wait();acc[sliced(f,d,4)]={};engine_start(f,t_zero+t_done);break;}
            case K::Mma:mma(f,in);break;
            case K::ARow:{
                // a.vwrite (direct), a.mul.row / a.fma.row (one rounding, ftz=0).
                u64 row=rs(a)&15;std::uint32_t scale=0;
                if(func==2)scale=std::uint32_t(rs(b));else{rv(b);if(func==3)scale=std::uint32_t(rs(c));}
                sync(f);engine_wait();
                tnca_matrix_ops::row_op(acc[sliced(f,d,4)][row],func,scale,func==2?PhysicalRegisters::Vector{}:f.v[b],mask);
                engine_start(f,func==1?t_row+t_done:t_row+t_pipe+1+t_done);break;}
            case K::AVread:{
                u64 row=rs(b)&15;sync(f);engine_wait();rv(d);
#ifdef TNCA_MUTATION_AVREAD_ROW
                row=(row+1)&15; // test-only mutant (separate build): proves end-to-end checks see wrong results
#endif
                auto& r=acc[sliced(f,a,4)][row];
                for(unsigned lane=0;lane<16;++lane)if(mask&(1<<lane))f.v[d][lane]=r[lane];
                publish(f,d,mask,t_acc);break;}
            default:throw std::runtime_error("MODEL_REFUSED uncovered instruction kind "+std::string(kind_name(in.kind)));
            }
            ++f.retired;++*c_instr;
            if(tracing)x.span("native instruction",id,begin,f.retired);
            if(id==0 && itrace())std::fprintf(itrace(),"I %llu %u %016llx %s.%u\n",(unsigned long long)lnow(f),f.role,(unsigned long long)f.pc,kind_name(in.kind),func);
            f.pc=next;
        }
    }
    void record_fault(unsigned status,unsigned code,u64 pc,const std::string& why){
        if(!aborting){aborting=true;fault.status=status;fault.code=code;fault.pc=pc;fault.why=why;}
        // ISA sec 10: a trap wakes every waiter that could otherwise block forever.
        for(auto& barrier:barriers)if(!barrier.error)barrier.invalidate();
    }
    // Four persistent Role Context processes per core, started once: a
    // program wakes the contexts its mask names (no process per program).
    const Launch* current=nullptr;unsigned role_remaining=0,role_active=0;u64 role_retired=0;
    std::array<sc_event,4> role_start;sc_event role_done;
    void start_roles(){
        for(unsigned role=0;role<4;++role)sc_spawn([this,role](){for(;;){wait(role_start[role]);run_role(role);}});
    }
    void run_role(unsigned role){
        const Launch& l=*current;
        unsigned base=(l.pair?(role&~1U):role)*64;
        Frame f(vrf,base);f.pc=l.pc;f.arg=l.arg;f.px=l.px;f.py=l.py;f.pz=l.pz;f.nx=l.nx;f.ny=l.ny;f.nz=l.nz;
        f.role=role;f.role_count=role_active;f.sliced=l.slice;f.slice_k=l.slice_k;f.slice_id=l.pair?role>>1:role;
        ++*c_role_issued[role];
        try{execute(f);++*c_role_completed[role];}
        catch(const ArchFault& e){record_fault(STATUS_FAULT,e.code,f.pc,e.what());}
        catch(const DeadlineExpired&){record_fault(STATUS_TIMEOUT,0,f.pc,"device deadline expired");}
        role_retired+=f.retired;
        --role_remaining;role_done.notify(SC_ZERO_TIME);
    }
    Outcome program(const Launch& l){
        require(l.roles>0 && l.roles<16,"invalid role mask");
        if(cyc)return cycle_program(l);
        require(role_remaining==0,"program started on a core with contexts still running");
        tensor.reset();
        for(auto& barrier:barriers)barrier.reset();
        aborting=false;fault=Outcome{};away=0;
        current=&l;role_active=unsigned(__builtin_popcount(l.roles));role_remaining=role_active;role_retired=0;
        ++*c_programs_issued;
        if(core_trace)core_trace.L(x.now(),l.pc,unsigned(l.roles));
        if(id==0 && itrace())std::fprintf(itrace(),"L %llu %016llx %u\n",(unsigned long long)x.now(),(unsigned long long)l.pc,l.roles);
        for(unsigned role=0;role<4;++role)if(l.roles&(1<<role))role_start[role].notify();
        while(role_remaining)wait(role_done);
        u64 retired=role_retired;
        // ISA sec 7: complete only when every role has exited and every
        // asynchronous command has completed.
        tensor.drain();engine_wait();
        while(!completions.empty())wait(completions_drained);
        if(!aborting)++*c_programs_completed;
        if(core_trace)core_trace.E(x.now());
        if(id==0 && itrace()){std::fprintf(itrace(),"E %llu\n",(unsigned long long)x.now());std::fflush(itrace());}
        Outcome out=aborting?fault:Outcome{};out.retired=retired;
        return out;
    }
    void report_classes(){for(unsigned k=0;k<unsigned(K::Count);++k)if(class_counts[k])x.counts[key("class_")+kind_name(K(k))]=class_counts[k];}
};

#include "cycle_core.inc"
#include "cycle_uncore.inc"
void Core::cycle_core_attach(){require(tm!=nullptr || true,"");cyc.reset(new CycleCore(*this));}
Outcome Core::cycle_program(const Launch& l){require(tm!=nullptr,"core_model=1 requires memory_model=1");return cyc->program(l);}

// The chip, its command loop and the process entry points are the platform's
// host side (chip_host.inc): the transport the evaluator drives and the cycle
// count it reports, built from these device parts.
#include "chip_host.inc"
