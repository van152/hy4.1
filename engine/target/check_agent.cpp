#include "decode.hpp"
#include "layout.hpp"
#include "../kernels/mla_tile.hpp"
#include <cassert>
#include <numeric>
#include <random>

using namespace hy4::target;

// Deliberately cross a head boundary and a 4 MiB reader boundary, with
// a nonzero prefix in the staging slot. Compare every bit, including K/V.
static void check_tiles() {
    using namespace hy4::mla_layout;
    constexpr size_t bytes = 10*head_rows*cols*sizeof(uint16_t);
    constexpr size_t split = 4*1024*1024, skip = 74;
    std::vector<std::byte> raw(bytes), packed(bytes+skip);
    std::mt19937 rng(85);
    for (auto& b : raw) b = std::byte(rng() & 255);
    std::memcpy(packed.data()+skip,raw.data(),bytes);
    pack(packed.data()+skip,packed.data(),0,split);
    pack(packed.data()+skip+split,packed.data()+split,split,bytes-split);
    for (int h = 0; h < 10; ++h) for (int r = 0; r < head_rows; ++r) {
        int base = h*head_rows*cols;
        for (int c = 0; c < cols; ++c) {
            int idx = r < key_rows ? key(r,c) : key_rows*cols+value(r-key_rows,c);
            assert(idx >= 0 && idx < head_rows*cols);
            assert(!std::memcmp(packed.data()+2*(base+idx),raw.data()+2*(base+r*cols+c),2));
        }
    }
    try { pack(raw.data(),packed.data(),1,panel_bytes); assert(false); }
    catch (const std::invalid_argument&) {}
}

static void check_peer_deadline() {
    using Time = PeerDeadline::Time;
    using Us = PeerDeadline::Us;
    PeerDeadline timer;
    const auto start = Time{}+Us(100);
    assert(!timer.active(start));
    timer.submitted(start);
    assert(!timer.due(start+Us(849)));
    // Another layer arrived before the gap: no mark at the old deadline.
    timer.submitted(start+Us(800));
    assert(!timer.due(start+Us(850)));
    assert(timer.due(start+Us(1650)));
    assert(!timer.due(start+Us(2299)));
    assert(timer.due(start+Us(2300)));
    assert(timer.due(start+Us(8700)));
    assert(!timer.due(start+Us(8701)));
    assert(!timer.due(start+Us(12800)));
    assert(!timer.active(start+Us(12800)));
    timer.submitted(start+Us(50000));
    assert(timer.due(start+Us(50850)));
    // A dormant worker terminates without a tick; a turn may exit immediately.
    bool initialized = false, ticked = false;
    {
        PeerGap idle([&] { initialized = true; },[&] { ticked = true; return true; });
        auto posts = idle.finish();
        assert(!posts);
    }
    assert(initialized && !ticked);
    { PeerGap short_turn([] {},[] { return false; }); short_turn.submitted(); }
    PeerGap failed([] { throw std::runtime_error("init"); },[] { return false; });
    try { failed.finish(); assert(false); }
    catch (const std::runtime_error&) {}
}

// An empty middle tile must not shift either neighbor. The same token
// slot may be reused in the last partial tile, but never within a tile.
static void check_resident_tiles() {
    using namespace hy4;
    using namespace hy4::prefill;
    constexpr int n = 2*tile_rows+13;
    std::vector<int> ids(n*routes);
    std::vector<float> gains(n*routes);
    auto owner = Schedule::prefix(8,8);
    for (int t = 0; t < n; ++t) for (int j = 0; j < routes; ++j) {
        const int r = t*routes+j;
        ids[r] = j;
        if (t < tile_rows ? t < j%8+1 : t >= 2*tile_rows && t-2*tile_rows <= 7-j%8)
            gains[r] = 1.f;
    }
    Schedule plan(n,ids.data(),owner,Policy::cpu,false,gains.data(),true,true);
    assert(plan.cpu.jobs.empty());
    std::vector<int> seen(n*routes);
    for (const auto* s : {&plan.local,&plan.peer}) {
        int first = 0;
        for (int t = 0; t < 3; ++t) {
            assert(s->ends[t]-first == (t == 1 ? 0 : 8));
            assert(s->narrow[t] == (t == 1 ? 0 : 4));
            for (int i = first; i < s->ends[t]; ++i) {
                const auto& job = s->jobs[i];
                assert((i-first < s->narrow[t]) == (job.count <= 4));
                assert(owner[job.expert] == (s == &plan.local ? 0 : 1));
                for (int b = 0; b < job.count; ++b) {
                    int index = t*packed_routes+job.route[b];
                    assert(index >= 0 && index < n*routes && ids[index] == job.expert);
                    ++seen[index];
                }
            }
            first = s->ends[t];
        }
    }
    for (int r = 0; r < n*routes; ++r) assert(seen[r] == int(gains[r]));
}

// Compare sparse bucket enumeration to an independent dense scan, including
// unused route fields (packets are copied to the other device as bytes).
static void check_plans() {
    using namespace hy4;
    std::mt19937 rng(289);
    int ids[max_batch*routes], slots[experts], order[experts];
    float gains[max_batch*routes];
    for (int k = 1; k <= max_batch; ++k) for (int trial = 0; trial < 128; ++trial) {
        std::iota(order,order+experts,0);
        for (int e = 0; e < experts; ++e)
            slots[e] = (trial && rng()%3) ? experts-1-e : -1;
        for (int t = 0; t < k; ++t) {
            std::shuffle(order,order+(trial%2 ? experts : routes),rng);
            for (int j = 0; j < routes; ++j) {
                int r = t*routes+j;
                ids[r] = order[j];
                gains[r] = trial && rng()%3 ? 1.f : 0.f;
            }
        }
        for (int flags = 0; flags < 4; ++flags) {
            Plan p(k,ids,flags&1 ? slots : nullptr,flags&2 ? gains : nullptr);
            Job ref[experts]{};
            bool partial = false;
            for (int r = 0; r < k*routes; ++r) {
                int e = flags&1 ? slots[ids[r]] : ids[r];
                if (e < 0 || ((flags&2) && !gains[r])) { partial = true; continue; }
                ref[e].expert = e;
                ref[e].route[ref[e].count++] = r;
            }
            assert(p.partial == partial && p.batch == k && p.offsets[0] == 0);
            int n = 0;
            for (int b = 0; b < 4; ++b) {
                for (const auto& j : ref) if (j.count > (1<<b)/2 && j.count <= (1<<b)) {
                    const auto& job = p.jobs.at(n++);
                    assert(job.expert == j.expert && job.count == j.count);
                    assert(std::equal(j.route,j.route+max_batch,job.route));
                }
                assert(p.offsets[b+1] == n);
            }
            assert(int(p.jobs.size()) == n);
        }
    }
    std::iota(ids,ids+routes,0);
    ids[routes-1] = 0;
    try { Plan bad(1,ids); assert(false); } catch (const std::invalid_argument&) {}
}

static void check_agent_tiles() {
    using namespace hy4;
    using namespace hy4::prefill;
    std::vector<int> prompt(20);
    std::iota(prompt.begin(),prompt.end(),9);
    auto seen = prompt;
    PromptTile t;
    assert(!t.matches(seen,8));
    t.prompt = &prompt;
    assert(t.matches(seen,8));
    for (int i : {6,7,8,19}) {
        ++seen[i];
        assert(!t.matches(seen,8));
        --seen[i];
    }
    t.owner = &seen; t.start = 8;
    assert(!t.take(&prompt,8) && !t.take(&seen,8));
    t.owner = &seen; t.start = 8;
    assert(!t.take(&seen,9));
    t.owner = &seen; t.start = 8;
    assert(t.take(&seen,8) && !t.take(&seen,8));
    seen.push_back(13);
    assert(!t.matches(seen,8));

    // Deliberately hot host input, with no resident traffic. Do not allow
    // the staged copy to change the job list or borrow any singleton mid.
    auto plan = [](int k, int active) {
        std::vector<int> ids(k*routes);
        std::vector<float> gains(k*routes);
        for (int i = 0; i < k*routes; ++i) {
            ids[i] = i%routes;
            gains[i] = i%routes < active ? 1.f : 0.f;
        }
        return Schedule(k,ids.data(),Schedule::prefix(0,0),Policy::cpu,false,gains.data(),true,true);
    };
    auto a = plan(48,16);
    auto p = GatePlan::choose(a,GQuant::Q3_K);
    assert(p.groups == 10 && p.jobs == 60 && p.hits == 480);
    assert(a.cpu.jobs.size() == 96 && a.cpu.jobs[60].expert == 10);
    assert(!GatePlan::choose(a,GQuant::Q4_K).groups);
    auto huge = plan(96,16);
    auto full = GatePlan::choose(huge,GQuant::Q2_K);
    assert(full.jobs == GatePlan::max_jobs && full.groups == 8 && full.hits == 768);
    assert(!GatePlan::choose(plan(23,16),GQuant::Q2_K).groups);
    assert(GatePlan::slot_capacity(GQuant::Q2_K) == 9);
    assert(GatePlan::slot_capacity(GQuant::Q3_K) == 7);
    assert(GatePlan::slot_capacity(GQuant::IQ4_XS) == 5);
    std::vector<int> ids(device_rows*routes);
    std::vector<float> gains(device_rows*routes);
    for (int t = 0; t < device_rows; ++t) {
        ids[t*routes] = 8+t%32;
        ids[t*routes+1] = t%8;
        gains[t*routes] = gains[t*routes+1] = .5f;
    }
    Schedule packed(device_rows,ids.data(),Schedule::prefix(0,8),Policy::cpu,false,gains.data(),true,true,true);
    assert(packed.peer.packed() && packed.peer.jobs.size() == 128);
    auto wide = GatePlan::choose(packed,GQuant::Q3_K);
    assert(wide.groups == 14 && wide.hits == 448 && wide.jobs == 56);
    assert(!GatePlan::choose(packed,GQuant::Q4_K).groups);
    a.peer.jobs.resize(1024);
    assert(!GatePlan::choose(a,GQuant::Q2_K).groups);
}

static void check_live_packet() {
    using namespace hy4;
    using namespace hy4::prefill;
    constexpr int n = device_rows;
    const auto owners = Schedule::prefix(15,15);
    std::vector<int> ids(n*routes);
    std::vector<float> gains(n*routes);
    // 5120 live slots exactly fill the old 256-token FP32 mid/part pair.
    for (int live : {0,1,7,8,9,769,3967,5119,5120,5121,6144}) {
        std::fill(gains.begin(),gains.end(),0.f);
        for (int r = 0; r < live; ++r) {
            int t = r%n, j = (r/n+7*t)%routes;
            int id = (r/n+11*t)%15;
            ids[t*routes+j] = id;
            gains[t*routes+j] = .25f;
        }
        Schedule plan(n,ids.data(),owners,Policy::cpu,false,gains.data(),true,true,true);
        const auto& tile = plan.local;
        assert(tile.hits == live);
        bool ok = tile.packed();
        assert(ok == (live && live <= 5120));
        if (!ok) { assert(tile.ends[3] == int(tile.jobs.size())); continue; }
        std::vector<int> lookup;
        for (int t = 0; t < n; ++t) {
            assert(tile.rows[t]>>16 == lookup.size());
            for (int j = 0; j < routes; ++j) {
                assert(bool(tile.rows[t] & (1u<<j)) == bool(gains[t*routes+j]));
                if (gains[t*routes+j]) lookup.push_back(t*routes+j);
            }
        }
        assert(int(lookup.size()) == live && tile.hits == live);
        for (int i = 0; i < int(tile.jobs.size()); ++i) {
            const auto& job = tile.jobs[i];
            assert((i < tile.narrow[0]) == (job.count <= 4));
            for (int b = 0; b < job.count; ++b) {
                int word = job.route[b];
                int& r = lookup.at(word&65535);
                assert(r >= 0 && r/routes == word>>16 && ids[r] == job.expert);
                r = -1;
            }
        }
        for (int r : lookup) assert(r == -1);
    }
}

// Compare the direct pass to the original per-tile packets, including
// a card that cannot compact while the other card can. Host counts may
// include rows pruned since the histogram was collected.
static void check_direct_schedule() {
    using namespace hy4;
    using namespace hy4::prefill;
    constexpr int n = device_rows;
    std::mt19937 rng(294);
    std::vector<int> ids(n*routes);
    std::vector<float> gains(n*routes);
    auto same = [](const auto& a, const auto& b) {
        return a.size() == b.size() && (a.empty() || !std::memcmp(a.data(),b.data(),a.size()*sizeof(Job)));
    };
    for (int trial = 0; trial < 96; ++trial) {
        auto owners = Schedule::prefix(trial%3 == 0 ? 300 : 75,trial%3 == 1 ? 320 : 87);
        int counts[experts]{};
        for (int t = 0; t < n; ++t) {
            int start = rng()%experts;
            for (int j = 0; j < routes; ++j) {
                int r = t*routes+j, e = ids[r] = (start+j*37)%experts;
                bool active = rng()%17 < unsigned(trial%18);
                if (active) ++counts[e];
                gains[r] = active && (owners[e] >= 0 || rng()%4) ? .25f : 0.f;
            }
        }
        Schedule ref(n,ids.data(),owners,Policy::cpu,false,gains.data(),true,true);
        Schedule a(n,ids.data(),owners,Policy::cpu,false,gains.data(),true,true,true,trial%2 ? counts : nullptr);
        assert(a.cpu.hits == ref.cpu.hits && same(a.cpu.jobs,ref.cpu.jobs));
        assert(a.mask == ref.mask && a.offsets == ref.offsets && a.cold == ref.cold);
        for (int d : {0,1}) {
            const auto& s = d ? a.peer : a.local;
            const auto& old = d ? ref.peer : ref.local;
            assert(s.hits == old.hits && s.packed() == (s.hits > 0 && s.hits <= 5120));
            if (!s.packed()) {
                assert(s.ends == old.ends && s.narrow == old.narrow && same(s.jobs,old.jobs));
                continue;
            }
            assert(s.separate == int(old.jobs.size()) && s.jobs.size() <= old.jobs.size());
            std::vector<int> slots;
            for (int t = 0; t < n; ++t) {
                assert((s.rows[t]>>16) == slots.size());
                for (int j = 0; j < routes; ++j) {
                    int r = t*routes+j;
                    bool active = gains[r] && owners[ids[r]] == d;
                    assert(active == bool(s.rows[t] & (1u<<j)));
                    if (active) slots.push_back(r);
                }
            }
            for (auto& job : s.jobs) for (int i = 0; i < job.count; ++i) {
                int word = job.route[i];
                int& r = slots.at(word&65535);
                assert(r >= 0 && r/routes == word>>16 && ids[r] == job.expert);
                r = -1;
            }
            assert(int(slots.size()) == s.hits && std::all_of(slots.begin(),slots.end(),[](int r){return r == -1;}));
        }
    }
}

static void check_engram_stripes() {
    using namespace hy4::target;
    assert(!split_site(1,35,false) && split_site(1,36,false));
    assert(!split_site(1,1023,true) && split_site(1,1024,true));
    assert(!split_site(11,32768,true) && !split_site(31,128,false));
    std::array<EngramLane,io_stripes-1> lanes;
    auto launch = [&](size_t j, auto task) { return lanes[j].submit(std::move(task)); };
    for (size_t n : {1,19,20,21,127,128,511,512,513,1023,1024,2049,32768}) {
        std::vector<int> out(n+2,-1);
        gather_stripes(n,launch,[&](size_t j, size_t start, size_t end) {
            assert(start <= end && end <= n && j < io_stripes);
            for (size_t i = start; i < end; ++i) out[1+i] = int(i);
        });
        assert(out.front() == -1 && out.back() == -1);
        for (size_t i = 0; i < n; ++i) assert(out[1+i] == int(i));
    }
    for (size_t fail = 0; fail <= io_stripes; ++fail) {
        std::array<int,io_stripes> done{};
        try {
            gather_stripes(129,launch,[&](size_t j, size_t, size_t) {
                if (j == fail) throw std::runtime_error("read");
                done[j] = 1;
            });
            assert(fail == io_stripes); // retry after the last failure
        } catch (const std::runtime_error&) { assert(fail < io_stripes); }
        for (size_t i = 0; i < io_stripes; ++i) assert(done[i] == (i != fail));
    }
    int finished = 0;
    try {
        gather_stripes(1024,[&](size_t j, auto task) {
            if (j == 1) throw std::runtime_error("submit");
            return launch(j,std::move(task));
        },[&](size_t, size_t, size_t) { ++finished; });
        assert(false);
    } catch (const std::runtime_error&) {}
    assert(finished == 1);
    {
        EngramLane ending;
        auto f = ending.submit([&,v=std::make_unique<int>(2)] { finished += *v; });
        // A dropped future is not a license to detach a borrowed task.
    }
    assert(finished == 3);
    DecodePolicy policy;
    DecodeScope scope(policy);
    assert(!scope.engram_batch());
    scope.policy.agent_io = true;
    auto* team = scope.engram_batch();
    assert(team && team == scope.engram_batch());
    std::array<int,io_stripes> count{};
    for (int i = 0; i < 16; ++i) {
        team->lead.submit([&] {
            team->gather(512,[&](size_t j, size_t a, size_t b) { count[j] += int(b-a); });
        }).get();
    }
    assert(std::accumulate(count.begin(),count.end(),0) == 16*512);
}

static void check_engram_carry() {
    using namespace hy4;
    int owner = 0, other = 0;
    EngramCarry carry;
    auto apply = [&](const std::vector<int64_t>& ids, int pos, size_t expected, bool publish = true) {
        const size_t n = ids.size();
        std::vector<Lookup> requests(n);
        std::vector<Row> rows(n);
        std::vector<int> slots(n);
        std::vector<EngramCarry::Entry> entries;
        auto raw = [](size_t id) {
            Row r;
            for (size_t j = 0; j < r.size(); ++j) r[j] = std::byte((id*7+j*3)&255);
            std::memcpy(r.data(),&id,sizeof(id));
            return r;
        };
        // Same head-local row in different heads must not alias.
        for (size_t i = 0; i < n; ++i) if (ids[i] >= 0)
            requests[i] = {11,size_t(ids[i]/100),size_t(ids[i]%100)};
        const auto* prior = carry.matches(&owner,11,pos) ? &carry : nullptr;
        auto hits = plan_rows(ids,requests,rows,slots,prior,publish ? &entries : nullptr);
        assert(hits == expected);
        if (publish) assert(entries.size() == requests.size()+hits);
        size_t last = 0;
        for (size_t j = 0; j < requests.size(); ++j) {
            size_t id = 100*requests[j].head+requests[j].row;
            assert(!j || last < id);
            rows[j] = raw(last = id);
        }
        for (size_t i = 0; i < n; ++i) if (ids[i] >= 0)
            assert(rows.at(slots[i]) == raw(ids[i]));
        if (publish) carry.publish(&owner,11,pos,std::move(entries),std::move(rows));
    };
    constexpr int k = EngramCarry::tile;
    apply({103,3,1,103,-1,0},0,0);
    assert(carry.matches(&owner,11,k));
    assert(!carry.matches(&other,11,k) && !carry.matches(&owner,21,k));
    assert(!carry.matches(&owner,11,k+1) && !carry.matches(&owner,11,0));
    apply({3,1,-1,1,0,103},k,4); // all reads elided; slots now refer to the suffix
    apply({203,3,203,102,103,0},2*k,3);
    apply({102,0,103,203},3*k,4,false); // an unpublished plan cannot replace the prior tile
    apply({3,203,103,8,8},3*k,3);
    apply({3,203,103,8,8},5*k,0); // discontinuous history
    apply({-1,-1},6*k,0);
    std::vector<int64_t> full(k*heads);
    for (size_t i = 0; i < full.size(); ++i) full[i] = (37*i)%1500;
    apply(full,7*k,0);
    std::reverse(full.begin(),full.end());
    apply(full,8*k,1500);
}

// Exercise drive itself, including pending anchor and discarded suffix.
// Raw argmax/draft always predicts 11; position-dependent target draws do
// not. An implementation sampling only the last row fails this check.
static void check_sampled_prefix() {
    using namespace hy4;
    struct Fixture {
        int pos = 0, chunk;
        float hidden[runtime::width]{};
        int length() const { return pos; }
        int chunk_size() const { return chunk; }
        size_t cold_panel_bytes() const { return 1; }
        int screen(const int*, int n) const { return n; }
        void rewind(int n) { assert(n <= pos); pos = n; }
        Capture capture() {
            Capture c{};
            c.k = 1;
            c.hidden = hidden;
            c.length = pos;
            for (auto& v : c.kv) v = {hidden,KVFormat::fp32,512};
            return c;
        }
        std::vector<float> prefill(const std::vector<int>& ids, bool final) {
            pos += int(ids.size());
            if (!final) return {};
            std::vector<float> row(runtime::vocab,-100);
            row[11] = row[12] = 0;
            return row;
        }
        std::vector<float> append(const std::vector<int>& ids, void*, int, StepStats*) {
            return prefill(ids,true);
        }
        std::vector<int> greedy(const std::vector<int>& ids, StepStats*) {
            auto s = DecodeScope::current->sampling;
            assert(s && s->n && s->tokens[s->n-1] == ids.front());
            std::vector<int> picks;
            for (int j = 0; j < int(ids.size()); ++j) {
                if (j) assert(s->tokens[s->n+j-1] == ids[j]);
                picks.push_back(s->uniform[j] < .5 ? 11 : 12);
            }
            pos += int(ids.size());
            return picks;
        }
    };
    Options opt;
    opt.adaptive = false;
    opt.sampling = {.6f,1,1,0,42};
    auto draft = [](int, const auto&, double*) {
        runtime::Proposal p{};
        std::fill_n(p.ids,runtime::queries,11);
        return p;
    };
    for (int chunk : {0, 8}) {
        Fixture f{0,chunk};
        auto out = drive(f,{9},128,draft,opt);
        assert(f.length() == 128 && out.tokens.size() == 128);
        assert(out.rounds.size() > 16 && out.rounds.size() < 127);
        for (int i = 0; i < 128; ++i)
            assert(out.tokens[i] == (opt.sampling.draw(i) < .5 ? 11 : 12));
    }
    for (int limit : {1, 3, 14, 95, 96, 97}) {
        Fixture f{0,8};
        opt.think_limit = limit;
        auto out = drive(f,{120029},128,draft,opt);
        assert(out.think_capped && f.length() == 128 && out.tokens.size() == 128);
        for (int i = 0; i < 128; ++i)
            assert(out.tokens[i] == (i == limit ? 120030 : opt.sampling.draw(i) < .5 ? 11 : 12));
    }
}

int main() {
    check_sampled_prefix();
    check_engram_carry();
    check_engram_stripes();
    check_direct_schedule();
    check_live_packet();
    check_agent_tiles();
    check_plans();
    check_resident_tiles();
    check_peer_deadline();
    check_tiles();
    static_assert(Layout::anchor_bytes == 30*512*1152);
    static_assert(Layout::anchor_cut(2047) == 0);
    static_assert(Layout::anchor_cut(3303) == 3236);
    static_assert(Layout::fallback(3232,4096,3236) == 0);
    static_assert(Layout::fallback(3236,4096,3236) == 3236);
    static_assert(Layout::fallback(4200,4096,3236) == 4096);
    static_assert(Layout::fallback(3236,2048,3236) == 3236);

    int tokens[] = {42,120030,13};
    DecodePolicy p;
    assert(p.cold == 0 && p.tail == 0 && p.local == 0 && p.peer == 0 && p.unrestricted == hy4::routes);
    p.reuse = .02f;
    p.committed(tokens,3);
    assert(p.reuse == .02f); // non-Agent policies never switch
    p.agent = p.agent_heat = true;
    p.committed(tokens,1);
    assert(p.agent_heat && p.reuse == .02f); // marker beyond accepted span
    p.committed(tokens+1,2);
    assert(!p.agent_heat && p.reuse == 0 && p.cold == 0 && p.tail == 0 && p.unrestricted == hy4::routes);
}
