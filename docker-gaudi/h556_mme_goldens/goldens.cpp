// h556 -- drive the shipped SynapseAI MME descriptor generator and dump what it emits.
//
// This is the "disasm" instrument for the question "why does SynapseAI run the MME
// faster than our raw CB does".  It does not simulate, it does not touch the card:
// it links libSynapseMme.so (the vendor's own generator, shipped with 1.24.2) and
// asks it for the descriptors of a GEMM we specify.
//
//   goldens --m 4096 --n 4096 --k 4096 --op ab --in bf16 --out fp32
//
// Output: for every candidate geometry, the brain's predicted utilisation / cycles,
// then the recipe the generator builds, then every activation's descriptor(s) as
// text (and as a hex word list for diffing against our h289 CB).
//
// Build: see build.sh.  The .so and its two dependencies live in
// gaudi-mme-instr-re/gaudi-synapse-libs/.

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <optional>
#include <sstream>
#include <string>
#include <vector>

#include "mme_common/mme_common_enum.h"
#include "mme_common/mme_brain.h"
#include "mme_common/mme_descriptor_generator_base.h"
#include "gaudi2/mme_descriptor_generator.h"
#include "utils/gaudi2_desc_dumper.h"

#include "mme_common/mme_params_factory.h"   // src/, static getMmeLayerParams()

using namespace MmeCommon;

namespace
{

struct Args
{
    unsigned m = 4096;
    unsigned n = 4096;
    unsigned k = 4096;
    std::string op = "ab";          // ab | abt | atb | atbt
    std::string in = "bf16";
    std::string out = "fp32";
    std::string geometry = "auto";  // auto | 4xw | 2xw | 2xh | 4xh
    std::string bLayout = "nk";     // nk (w dim0 = N) | kn (w dim0 = K)
    bool dumpAllGeos = true;
    bool text = true;
    bool full = true;
    bool wordsOnly = false;
    unsigned engine = 0;
};

EMmeDataType parseIn(const std::string& s)
{
    if (s == "bf16") return e_type_bf16;
    if (s == "fp16") return e_type_fp16;
    if (s == "fp32") return e_type_fp32;
    if (s == "fp8")  return e_type_fp8_152;
    std::cerr << "unknown input type " << s << "\n";
    std::exit(2);
}

EMmeDataType parseOut(const std::string& s)
{
    if (s == "bf16") return e_type_bf16;
    if (s == "fp16") return e_type_fp16;
    if (s == "fp32") return e_type_fp32;
    std::cerr << "unknown output type " << s << "\n";
    std::exit(2);
}

EMmeOpType parseOp(const std::string& s)
{
    if (s == "ab")   return e_mme_ab;
    if (s == "abt")  return e_mme_abt;
    if (s == "atb")  return e_mme_atb;
    if (s == "atbt") return e_mme_atbt;
    std::cerr << "unknown op " << s << "\n";
    std::exit(2);
}

EMmeGeometry parseGeo(const std::string& s, bool& ok)
{
    ok = true;
    if (s == "4xw") return e_mme_geometry_4xw;
    if (s == "2xw") return e_mme_geometry_2xw;
    if (s == "2xh") return e_mme_geometry_2xh;
    if (s == "4xh") return e_mme_geometry_4xh;
    ok = false;
    return e_mme_geometry_2xh;
}

// 5D view, fcd first, strides in elements.
MmeTensorView mkView(const std::vector<unsigned>& dims, EMmeDataType dt)
{
    MmeTensorView v;
    v.elementType = dt;
    unsigned acc = 1;
    unsigned i   = 0;
    for (; i < dims.size() && i < MME_MAX_TENSOR_DIMS; ++i)
    {
        v.sizes[i]   = dims[i];
        v.strides[i] = acc;
        acc *= dims[i];
    }
    for (; i < MME_MAX_TENSOR_DIMS; ++i)
    {
        v.sizes[i]   = 1;
        v.strides[i] = acc;
    }
    return v;
}

std::string geoName(EMmeGeometry g)
{
    switch (g)
    {
        case e_mme_geometry_4xw: return "4xw";
        case e_mme_geometry_2xw: return "2xw";
        case e_mme_geometry_2xh: return "2xh";
        case e_mme_geometry_4xh: return "4xh";
        default:                 return "?";
    }
}

MmeLayerParams buildParams(const Args& a)
{
    MmeLayerParams p = getMmeLayerParams(e_mme_Gaudi2);
    p.opType         = parseOp(a.op);
    p.nodeName       = "h556-gemm";

    const auto inDt  = parseIn(a.in);
    const auto outDt = parseOut(a.out);

    // MME storage convention (bgemm configs in mme_verification): the fcd (dim 0) is
    // the contraction dim for A, the output dim for C, and either one for B depending
    // on the op.  We try the two B layouts because that is the one convention the
    // configs do not pin unambiguously.
    //
    //   x = A : dims {K, M}
    //   w = B : dims {N, K}   ("nk")   or {K, N} ("kn")
    //   y = C : dims {N, M}
    p.x = mkView({a.k, a.m}, inDt);
    p.w = (a.bLayout == "kn") ? mkView({a.k, a.n}, inDt) : mkView({a.n, a.k}, inDt);
    p.y = mkView({a.n, a.m}, outDt);

    p.spBase = 0;
    p.spSize = 1;
    for (unsigned d = 1; d < MME_MAX_TENSOR_DIMS; ++d)
    {
        p.spSize *= p.y.sizes[d];
    }

    p.strategy.pattern       = e_mme_sp_reduction_fck;
    p.strategy.pipelineLevel = 1;
    p.strategy.loweringEn    = true;
    p.strategy.flattenEn     = true;
    p.strategy.sbReuse       = false;

    p.controls.signalingMode = e_mme_signaling_once;
    p.controls.squashIORois  = true;

    p.useDescCache = false;  // never take a cached activation set during a study
    return p;
}

void printPerf(const char* tag, const MmeLayerParams& p, MmeBrain& brain)
{
    PerfAttr perf{};
    brain.getPerfAttr(p, perf);
    std::cout << "  " << std::left << std::setw(18) << tag << " geo=" << std::setw(4) << geoName(p.strategy.geometry)
              << " pattern=" << unsigned(p.strategy.pattern) << " util=" << std::fixed << std::setprecision(4)
              << perf.mmeUtilization << " cycles=" << perf.expectedRuntimeCycles << " acts=" << perf.numOfActivations
              << " fetchA=" << perf.fetchNrA << " fetchB=" << perf.fetchNrB << "\n";
}

}  // namespace

int main(int argc, char** argv)
{
    Args a;
    for (int i = 1; i < argc; ++i)
    {
        std::string f = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) { std::cerr << "missing value for " << f << "\n"; std::exit(2); }
            return argv[++i];
        };
        if      (f == "--m")     a.m = std::stoul(next());
        else if (f == "--n")     a.n = std::stoul(next());
        else if (f == "--k")     a.k = std::stoul(next());
        else if (f == "--op")    a.op = next();
        else if (f == "--in")    a.in = next();
        else if (f == "--out")   a.out = next();
        else if (f == "--geo")   a.geometry = next();
        else if (f == "--blay")  a.bLayout = next();
        else if (f == "--hex")   a.text = false;
        else if (f == "--nofull") a.full = false;
        else if (f == "--words") a.wordsOnly = true;
        else if (f == "--engine") a.engine = std::stoul(next());
        else if (f == "--help" || f == "-h")
        {
            std::cout << "usage: goldens [--m M] [--n N] [--k K] [--op ab|abt|atb|atbt]"
                         " [--in bf16|fp16|fp32|fp8] [--out bf16|fp16|fp32]"
                         " [--geo auto|4xw|2xw|2xh|4xh] [--blay nk|kn] [--hex] [--nofull]\n";
            return 0;
        }
        else { std::cerr << "unknown arg " << f << "\n"; return 2; }
    }

    MmeLayerParams p = buildParams(a);

    std::cout << "== h556 goldens: M=" << a.m << " N=" << a.n << " K=" << a.k << " op=" << a.op << " in=" << a.in
              << " out=" << a.out << " blay=" << a.bLayout << " ==\n";
    std::cout << "views: x=[" << p.x.sizes[0] << "," << p.x.sizes[1] << "] w=[" << p.w.sizes[0] << ","
              << p.w.sizes[1] << "] y=[" << p.y.sizes[0] << "," << p.y.sizes[1] << "] spSize=" << p.spSize << "\n";

    // --- 1. what the brain thinks of every geometry -------------------------------
    {
        MmeBrain brain(e_mme_Gaudi2);
        std::cout << "\n-- brain: candidate geometries (params as given) --\n";
        std::vector<EMmeGeometry> geos;
        try
        {
            geos = brain.getGeometries(p);
        }
        catch (const std::exception& e)
        {
            std::cout << "  getGeometries threw: " << e.what() << "\n";
        }
        std::cout << "  available:";
        for (auto g : geos) std::cout << " " << geoName(g);
        std::cout << "\n";

        MmeLayerParams q = p;
        for (bool walkDown : {false, true})
        {
            q.strategy.pattern = walkDown ? e_mme_sp_reduction_fkc : e_mme_sp_reduction_fck;
            for (auto g : geos)
            {
                q.strategy.geometry = g;
                std::ostringstream tag;
                tag << (walkDown ? "fkc" : "fck") << "/" << geoName(g);
                try
                {
                    printPerf(tag.str().c_str(), q, brain);
                }
                catch (const std::exception& e)
                {
                    std::cout << "  " << tag.str() << " threw: " << e.what() << "\n";
                }
            }
        }

        std::cout << "\n-- brain: recommended strategy --\n";
        MmeLayerParams r = p;
        try
        {
            brain.getRecommendedStrategy(r);
            std::cout << "  chosen geo=" << geoName(r.strategy.geometry) << " pattern=" << unsigned(r.strategy.pattern)
                      << " sbReuse=" << r.strategy.sbReuse << " pipeline=" << r.strategy.pipelineLevel
                      << " cdConc=" << unsigned(r.strategy.cdConcurrencyEn)
                      << " batchConc=" << unsigned(r.strategy.batchConcurrencyEn) << "\n";
            printPerf("recommended", r, brain);
        }
        catch (const std::exception& e)
        {
            std::cout << "  getRecommendedStrategy threw: " << e.what() << "\n";
        }

        if (a.geometry != "auto")
        {
            bool ok = false;
            auto g  = parseGeo(a.geometry, ok);
            if (ok) p.strategy.geometry = g;
        }
        else
        {
            p.strategy.geometry = r.strategy.geometry;
        }
    }

    // --- 2. build the descriptors --------------------------------------------------
    std::cout << "\n-- generator: geo=" << geoName(p.strategy.geometry) << " --\n";
    auto gen = Gaudi2::MmeDescriptorGenerator::createMmeDescGenerator();
    if (!gen)
    {
        std::cerr << "createMmeDescGenerator() returned null\n";
        return 1;
    }
    gen->setParams(p);
    gen->mmeGenerateActivations();

    for (const auto& dbg : gen->getRecipeDebugInfo()) std::cout << "  [recipe] " << dbg << "\n";

    const unsigned actNr = gen->getMmeActivationNr();
    std::cout << "  activations=" << actNr << " descriptorsPerActivation=" << Gaudi2::Mme::MME_CORE_MASTERS_NR
              << "\n";

    // --- 3. dump every descriptor ---------------------------------------------------
    Gaudi2DescriptorDumper dumper;
    unsigned idx = 0;
    unsigned tiles = 0;
    for (const auto& act : gen->getMmeActivations())
    {
        std::cout << "\n=== activation " << idx << ": numSignals=" << act.numSignals
                  << " numTetrises=" << act.numTetrises << " numRollups=" << act.numRollups
                  << " spView=" << act.spView.viewSize << " fcdView=" << act.fcdView.viewSize << " ===\n";
        for (unsigned d = 0; d < act.descriptors.size(); ++d)
        {
            const auto& desc = act.getDesc(d);
            std::cout << "--- activation " << idx << " desc " << d << " (engine " << d << ") ---\n";
            //  header words first: these are the ones we diff against h289 by eye
            const uint32_t* w = reinterpret_cast<const uint32_t*>(&desc);
            if (a.wordsOnly)
            {
                if (idx == 0 && d == a.engine)
                {
                    for (unsigned i = 0; i < 182; ++i) std::printf("d%03u %08x\n", i, w[i]);
                }
                continue;
            }
            std::cout << "  words[0..7] =";
            for (unsigned i = 0; i < 8; ++i) std::cout << " 0x" << std::hex << std::setw(8) << std::setfill('0') << w[i];
            std::cout << std::dec << std::setfill(' ') << "\n";
            if (a.text)
            {
                std::cout << dumper.dump(desc, d, /*asBinary*/ false, a.full);
            }
            else
            {
                // raw 182-dword dump in the same order our CB carries it
                for (unsigned i = 0; i < 182; ++i)
                {
                    std::printf("%08x%c", w[i], ((i % 8) == 7) ? '\n' : ' ');
                }
                std::cout << "\n";
            }
        }
        tiles += act.numTetrises;
        ++idx;
    }
    std::cout << "\n== totals: activations=" << idx << " tiles=" << tiles << " ==\n";
    return 0;
}
