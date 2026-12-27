//==============================================================================
// The cycle-level matrix engine (tnca_matrix.v) of the cycle core
// [CORE_TIMING.md 4.1], extended with R42: m.mma.f32.async (MAC_F32),
// m.mmv.dp.async (MTX_GEMV 1 register GEMV_STREAM & MTX_GEMV 2 matrix stream),
// and WREG (CLKFIX2 bit 2: +1 cycle on a.vwrite).
//==============================================================================
struct CycleMatrix {
    CycleCore& k;
    enum St {IDLE,ZERO,LOADA,LOADB,MAC,ROW,DRAIN,DONE};
    St st=IDLE;
    struct Cmd {unsigned op=1;unsigned slot=0,va=0,vb=0,K=16,dt=0,rctx=0,rowop=0,row=0;bool bar_en=false,sf_en=false;u64 token=0,sf_token=0;
                bool elem8=false;unsigned a_regs=0;bool use_abuf=false;PhysicalRegisters::Vector vdata{};std::uint32_t scale=0;unsigned mask=0;
                // R41 G2 m.mma.dp (MAC_DP lanes) & R42 m.mma.f32 / m.mmv.dp (register + matrix stream)
                bool dp=false,elemB8=false,f32=false,gv=false,gsx=false;unsigned bdt=0,kstep=1,k_lim=16,xoff=0,nx=0,gv_s=1;} cmd;
    unsigned kk=0,mm=0,la=0,drain=0;bool pending=false;   // pending: a port-3 read issued this cycle, data next cycle
    // GEMV_STREAM (register-mode m.mmv.dp on banked VRF): read requests issued ahead of S_MAC
    unsigned q_kk=0,q_mm=0;bool q_done=false;
    std::vector<PhysicalRegisters::Vector> A,B;std::vector<bool> a_have,b_have;
    u64 done_at=0,srcfree_at=0;unsigned done_slot=0;bool done_bar=false;u64 done_token=0,srcfree_token=0;
    explicit CycleMatrix(CycleCore& core):k(core){}
    bool busy()const{return st!=IDLE;}
    void reset(){st=IDLE;pending=false;q_done=false;done_at=srcfree_at=0;srcfree_token=0;}
    unsigned k_limit()const{return cmd.k_lim;}
    bool gvs()const{return cmd.gv && !cmd.gsx;}   // GEMV_STREAM = 1 on banked VRF
    bool vrf_stream()const{return gvs() && st==MAC;}
    bool ms_take()const{return st==MAC && cmd.gsx && k.txf.ms_valid();}
    // the register port 3 asks for this cycle (tnca_matrix.v), or ~0u
    unsigned read_index()const{
        if(!vrf_stream() && pending)return ~0u;
        if(st==LOADA)return cmd.va+la;
        if(st==LOADB)return cmd.vb+(cmd.f32?kk:(cmd.elemB8?kk/4:kk/2));
        if(st==MAC){
            if(cmd.gsx)return ~0u;
            if(gvs()){if(q_done)return ~0u;return cmd.vb+q_mm*cmd.gv_s+(q_kk/cmd.kstep);}
            if(!cmd.use_abuf){unsigned a_flat=mm*k_limit()+kk;return cmd.va+(cmd.f32?mm:(cmd.elem8?a_flat/64:a_flat/32));}
        }
        return ~0u;
    }
    bool vrf_req()const{return read_index()!=~0u;}
    void issue(const Cmd& c0){
        cmd=c0;kk=mm=la=drain=0;q_kk=q_mm=0;q_done=false;pending=false;
        if(cmd.op==0){st=ZERO;return;}
        if(cmd.op==2){st=ROW;return;}
        if(cmd.f32){
            cmd.dp=false;cmd.gv=false;cmd.gsx=false;cmd.elem8=false;cmd.elemB8=false;
            cmd.kstep=1;cmd.k_lim=16;cmd.a_regs=16;cmd.use_abuf=k.c.abuf;
            A.assign(16,PhysicalRegisters::Vector{});a_have.assign(16,false);
            B.assign(16,PhysicalRegisters::Vector{});b_have.assign(16,false);
            st=cmd.use_abuf?LOADA:LOADB;
            return;
        }
        cmd.elem8=cmd.dt>=2;
        if(!cmd.dp)cmd.bdt=cmd.dt;
        cmd.elemB8=cmd.bdt>=2;
        cmd.kstep=!cmd.dp?1:(cmd.dt==3 && cmd.bdt==3)?4:2;
        if(cmd.gv){
            cmd.use_abuf=true;
            if(cmd.gsx){
                cmd.a_regs=cmd.nx;
                cmd.k_lim=cmd.elem8?cmd.nx*64:cmd.nx*32;
                cmd.gv_s=cmd.k_lim/cmd.kstep;
                A.assign(cmd.a_regs,PhysicalRegisters::Vector{});a_have.assign(cmd.a_regs,false);
                B.clear();b_have.clear();
            }else{
                cmd.a_regs=1;
                cmd.k_lim=cmd.gv_s*cmd.kstep;
                A.assign(1,PhysicalRegisters::Vector{});a_have.assign(1,false);
                B.assign(16*cmd.gv_s,PhysicalRegisters::Vector{});b_have.assign(16*cmd.gv_s,false);
            }
            st=LOADA;
            return;
        }
        cmd.k_lim=cmd.K;
        cmd.a_regs=cmd.elem8?cmd.K/4:cmd.K/2;
        cmd.use_abuf=k.c.abuf && (cmd.elem8?cmd.K!=64:cmd.K==16);
        unsigned b_regs=tnca_matrix_ops::fragment_registers(cmd.K,16,cmd.bdt);
        A.assign(cmd.a_regs,PhysicalRegisters::Vector{});a_have.assign(cmd.a_regs,false);
        B.assign(b_regs,PhysicalRegisters::Vector{});b_have.assign(b_regs,false);
        st=cmd.use_abuf?LOADA:LOADB;
    }
    void stream_mac_row(unsigned m,unsigned s,const std::array<u64,8>& line_u64){
        unsigned fa=tnca_matrix_ops::format_of(cmd.dt),fb=tnca_matrix_ops::format_of(cmd.bdt);
        unsigned ba=tnca_matrix_ops::element_bytes(cmd.dt),bb=tnca_matrix_ops::element_bytes(cmd.bdt);
        unsigned g=cmd.kstep;
        std::vector<PhysicalRegisters::Vector> lv(1);
        for(unsigned w=0;w<8;++w){lv[0][2*w]=std::uint32_t(line_u64[w]);lv[0][2*w+1]=std::uint32_t(line_u64[w]>>32);}
        auto& C=k.c.acc[cmd.slot];
        for(unsigned n=0;n<16;++n){
            tnca_matrix_ops::U32 a[4],b[4];
            for(unsigned j=0;j<g;++j){a[j]=tnca_matrix_ops::element(A,s*g+j,ba);b[j]=tnca_matrix_ops::element(lv,j*16+n,bb);}
            C[m][n]=tnca_matrix_dp::group_step(fa,fb,a,b,g,C[m][n]);
        }
    }
    // `accepted`: the arbiter took this cycle's request; `data_now`: the response of last cycle's request
    void edge(bool accepted,bool data_now,const PhysicalRegisters::Vector& data,bool ms_v,const std::array<u64,8>& ms_d){
        const u64 t=k.t;
        bool have=data_now;   // !vrf_wait during this cycle
        if(accepted && !vrf_stream())pending=true;
        if(data_now && !vrf_stream())pending=false;
        switch(st){
        case IDLE:break;
        case ZERO:if(mm==15){mm=0;st=DONE;}else ++mm;break;
        case LOADA:if(have){
                if(la<A.size()){A[la]=data;a_have[la]=true;}
                if(la+1==cmd.a_regs){st=cmd.gv?MAC:LOADB;}else ++la;
            }break;
        case LOADB:if(have){
                unsigned bi=cmd.f32?kk:(cmd.elemB8?kk/4:kk/2);
                if(bi<B.size()){B[bi]=data;b_have[bi]=true;}
                mm=0;st=MAC;
            }break;
        case MAC:{
            if(gvs() && accepted){
                if(q_mm==15){q_mm=0;if(q_kk==k_limit()-cmd.kstep)q_done=true;else q_kk+=cmd.kstep;}
                else ++q_mm;
            }
            const bool mac_go=cmd.gsx?ms_v:(cmd.gv?have:(cmd.use_abuf || have));
            if(mac_go){
                if(cmd.gsx){
                    stream_mac_row(mm,kk/cmd.kstep,ms_d);
                }else if(cmd.gv){
                    unsigned bi=mm*cmd.gv_s+(kk/cmd.kstep);
                    if(bi<B.size()){B[bi]=data;b_have[bi]=true;}
                }else if(!cmd.use_abuf){
                    unsigned a_flat=mm*k_limit()+kk;unsigned ai=cmd.f32?mm:(cmd.elem8?a_flat/64:a_flat/32);
                    if(ai<A.size() && !a_have[ai]){A[ai]=data;a_have[ai]=true;}
                }
                if(mm==15){mm=0;
                    if(kk==k_limit()-cmd.kstep){
                        if(cmd.sf_en){srcfree_at=t+1;srcfree_token=cmd.sf_token;}
                        drain=k.mtx_pipe+1;
                        if(!cmd.gsx)finish_product();
                        st=DRAIN;
                    }else{kk+=cmd.kstep;st=cmd.gv?MAC:LOADB;}
                }else ++mm;
            }break;}
        case ROW:if(cmd.rowop==0){if(k.mtx_wreg){drain=0;st=DRAIN;}else st=DONE;}else{drain=k.mtx_pipe+1;st=DRAIN;}break;
        case DRAIN:if(drain==0){st=DONE;}else --drain;break;
        case DONE:done_at=t+1;done_slot=cmd.slot;done_bar=cmd.bar_en;done_token=cmd.token;st=IDLE;break;
        }
    }
    void finish_product(){
        // registers never read (a short fragment) stay as read at issue: fill from the file now
        Frame& f=k.F(cmd.rctx);
        for(unsigned i=0;i<A.size();++i)if(!a_have[i])A[i]=f.physical->read(f.vbase+cmd.va+i,sc_time_stamp());
        for(unsigned i=0;i<B.size();++i)if(!b_have[i])B[i]=f.physical->read(f.vbase+cmd.vb+i,sc_time_stamp());
        if(cmd.f32)tnca_matrix_ops::mma_f32(k.c.acc[cmd.slot],A,B);
        else if(cmd.gv)tnca_matrix_ops::mmv_dp(k.c.acc[cmd.slot],A,B,cmd.gv_s,cmd.xoff,cmd.dt,cmd.bdt);
        else if(cmd.dp)tnca_matrix_ops::mma_dp(k.c.acc[cmd.slot],A,B,cmd.K,cmd.dt,cmd.bdt);
        else tnca_matrix_ops::mma(k.c.acc[cmd.slot],A,B,cmd.K,cmd.dt);
    }
};
