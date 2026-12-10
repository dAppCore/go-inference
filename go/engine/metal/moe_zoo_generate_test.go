// SPDX-Licence-Identifier: EUPL-1.2

//go:build darwin && arm64

package native

import (
	"os"
	"testing"

	core "github.com/dappcore/go"
	"github.com/dappcore/go-inference/go/model"
	_ "github.com/dappcore/go-inference/go/model/arch/Qwen/qwenmoe"           // register "qwen2_moe" (this file's qwenmoe fixture's arch)
	_ "github.com/dappcore/go-inference/go/model/arch/databricks/dbrx"        // register "dbrx" (this file's dbrx fixture's arch)
	_ "github.com/dappcore/go-inference/go/model/arch/ibm-granite/granitemoe" // register "granitemoe" (this file's granitemoe fixture's arch)
	_ "github.com/dappcore/go-inference/go/model/arch/mistralai/mixtral"      // register "mixtral" (this file's mixtral fixtures' arch)
	"github.com/dappcore/go-inference/go/model/safetensors"
	coreio "github.com/dappcore/go-io/go"
)

// moe_zoo_generate_test.go — the end-to-end serve receipts for #59's zoo MoE arches actually SERVING:
// a small mixtral-shaped and dbrx-shaped bf16 checkpoint, a quantised mixtral-shaped checkpoint, a
// qwenmoe-shaped bf16 checkpoint with an always-on shared expert, and a granitemoe-shaped bf16
// checkpoint with a checkpoint-native fused expert tensor, all load through the factory route and
// Generate real tokens — proving every named gap closed: (a) the bf16/quant MoE step decode no longer
// assumes gemma4's five-sandwich-norm, always-on-local-MLP shape (moe_block.go, decode_forward_
// arch_quant.go); (b) packExperts now packs the quantised scales/biases triple alongside the weight
// (model/arch/mistralai/mixtral/weights.go and its dbrx/olmoe/qwenmoe siblings); (c) MoELayerWeights
// (bf16) carries the shared-expert quad (SharedGateW/UpW/DownW/SigmoidW + SharedDFF) and
// moeBlockBF16AfterRouterWithBufferPooled adds its contribution — a bf16 qwenmoe layer no longer
// silently drops it; (d) that same executor reads a checkpoint-native fused ExpGateUpW (granitemoe),
// offset-split by ExpertDFF rows, not just the split ExpGateW/ExpUpW layout.
//
// The quantised fixture calls LoadDir directly — the unmodified, literal factory route — because
// load_shared.go's loadedToQuant already wires a LoadedModel's MoE block onto the native quant
// struct (moeToQuant), so the quant route needed no upstream fix here.
//
// The bf16 fixtures do NOT call LoadDir/LoadTokenModelDir directly: buildZooBF16Session below runs
// the REAL model.Load + the REAL loadedToBF16 + the REAL buildShardBuffers + the REAL
// newArchSessionShards — every production step LoadDir itself calls — then re-applies moeLoadedToBF16
// per MoE layer. That per-layer re-apply is belt-and-braces, not a missing-wire workaround: commit
// 6721442d ("#59 wire moeLoadedToBF16 into loadedToBF16") already made load_shared.go's loadedToBF16
// call `l.MoE = moeLoadedToBF16(L.MoE, m.Arch)` itself, so the loop below is idempotent — kept so this
// file's fixtures stay independent of that wiring's exact call site.

// bf16TensorVals bf16-encodes values as a safetensors.Tensor of the given logical shape.
func bf16TensorVals(values []float32, shape ...int) safetensors.Tensor {
	return safetensors.Tensor{Dtype: "BF16", Shape: shape, Data: toBF16Bytes(values)}
}

// writeCheckpointDir materialises tensors + configJSON as an on-disk checkpoint directory model.Load
// reads straight off disk — the shared body of writeTinyMixtralDir/writeTinyDBRXDir-style helpers
// across the arch packages' own load_test.go files, reused here as one generic version.
func writeCheckpointDir(t *testing.T, configJSON string, tensors map[string]safetensors.Tensor) string {
	t.Helper()
	dir := t.TempDir()
	if err := coreio.Local.Write(core.PathJoin(dir, "config.json"), configJSON); err != nil {
		t.Fatalf("write config.json: %v", err)
	}
	blob, err := safetensors.Encode(tensors)
	if err != nil {
		t.Fatalf("encode weights: %v", err)
	}
	if err := coreio.Local.Write(core.PathJoin(dir, "model.safetensors"), string(blob)); err != nil {
		t.Fatalf("write model.safetensors: %v", err)
	}
	return dir
}

// zooMixtralBF16Config is the SAME synthetic shape mixtral/load_test.go's TestTinyMixtralFactoryLoad_Good
// already proves loads through model.Load: 1 layer, 2 experts, top-1.
// hidden_size 64 / num_attention_heads 2 gives headDim 32 — the paged SDPA kernel's floor
// (encSDPAPagedDecodeStrided requires headDim a multiple of 32, at most 512).
// hidden_act (#63) matches every real Mixtral checkpoint's declared "silu" — this fixture now
// genuinely exercises moeBlockBF16AfterRouterWithBufferPooled's SiLU gate instead of silently
// running gemma4's GELU by omission; the generated ids below change accordingly (the test asserts
// vocab range + determinism only, never hardcoded ids, so no expectation needed updating).
const zooMixtralBF16Config = `{"model_type":"mixtral","hidden_size":64,"intermediate_size":12,"num_hidden_layers":1,` +
	`"num_attention_heads":2,"num_key_value_heads":1,"num_local_experts":2,"num_experts_per_tok":1,` +
	`"vocab_size":32,"rms_norm_eps":1e-5,"rope_theta":10000,"tie_word_embeddings":false,"hidden_act":"silu"}`

// writeZooMixtralBF16Dir writes a small bf16 Mixtral checkpoint: real per-expert w1/w2/w3 tensors
// (packExperts synthesises the packed triple at NormalizeConfig time), no shared expert, one
// pre-FFN norm — the llama-family zoo shape gap (a) makes legal.
func writeZooMixtralBF16Dir(t *testing.T) string {
	t.Helper()
	const hidden, ff, vocab, heads, kvHeads, headDim, experts = 64, 12, 32, 2, 1, 32, 2
	salt := 1
	next := func(n int) []float32 {
		v := syntheticFloat32(n, salt)
		salt++
		return v
	}
	tensors := map[string]safetensors.Tensor{
		"model.embed_tokens.weight":                      bf16TensorVals(next(vocab*hidden), vocab, hidden),
		"model.norm.weight":                              bf16Ones(hidden),
		"lm_head.weight":                                 bf16TensorVals(next(vocab*hidden), vocab, hidden),
		"model.layers.0.input_layernorm.weight":          bf16Ones(hidden),
		"model.layers.0.post_attention_layernorm.weight": bf16Ones(hidden),
		"model.layers.0.self_attn.q_proj.weight":         bf16TensorVals(next(heads*headDim*hidden), heads*headDim, hidden),
		"model.layers.0.self_attn.k_proj.weight":         bf16TensorVals(next(kvHeads*headDim*hidden), kvHeads*headDim, hidden),
		"model.layers.0.self_attn.v_proj.weight":         bf16TensorVals(next(kvHeads*headDim*hidden), kvHeads*headDim, hidden),
		"model.layers.0.self_attn.o_proj.weight":         bf16TensorVals(next(hidden*heads*headDim), hidden, heads*headDim),
		"model.layers.0.block_sparse_moe.gate.weight":    bf16TensorVals(next(experts*hidden), experts, hidden),
	}
	for e := range experts {
		prefix := core.Sprintf("model.layers.0.block_sparse_moe.experts.%d", e)
		tensors[prefix+".w1.weight"] = bf16TensorVals(next(ff*hidden), ff, hidden)
		tensors[prefix+".w3.weight"] = bf16TensorVals(next(ff*hidden), ff, hidden)
		tensors[prefix+".w2.weight"] = bf16TensorVals(next(hidden*ff), hidden, ff)
	}
	return writeCheckpointDir(t, zooMixtralBF16Config, tensors)
}

// zooDBRXBF16Config is the SAME synthetic shape dbrx/load_test.go's TestTinyDBRXFactoryLoad_Good
// already proves loads through model.Load: 1 layer, 4 experts, top-2, the RAW fused-tensor layout
// (NormalizeWeights + packExperts run inside model.Load's NormalizeConfig hook).
// d_model 64 / n_heads 2 gives headDim 32 — the paged SDPA kernel's floor (see zooMixtralBF16Config).
// ffn_config.ffn_act_fn.name (#63) matches every real DBRX checkpoint's declared "silu" — see
// zooMixtralBF16Config's identical note; this fixture's generated ids change accordingly (no
// hardcoded expectation to update — the test asserts vocab range + determinism only).
const zooDBRXBF16Config = `{"model_type":"dbrx","d_model":64,"n_heads":2,"n_layers":1,"vocab_size":32,` +
	`"attn_config":{"kv_n_heads":1,"rope_theta":10000},"ffn_config":{"ffn_hidden_size":12,"moe_num_experts":4,"moe_top_k":2,"ffn_act_fn":{"name":"silu"}}}`

// writeZooDBRXBF16Dir writes a small bf16 DBRX checkpoint in the real fused-tensor layout
// (transformer.blocks.0.ffn.experts.mlp.w1/v1/w2, one 3-D tensor per role covering every expert) —
// dbrx.NormalizeWeights slices+transposes it into per-expert tensors, then packExperts re-packs.
// NormalizeWeights reads tensor.Data by explicit byte width (BF16 ⇒ 2), never tensor.Shape, so the
// Shape metadata below only needs to carry the right total element count, exactly mirroring
// dbrx/load_test.go's own F32 fixture's shape choices.
func writeZooDBRXBF16Dir(t *testing.T) string {
	t.Helper()
	const hidden, vocab, expertFF, heads, kvHeads, headDim, experts = 64, 32, 12, 2, 1, 32, 4
	salt := 1
	next := func(n int) []float32 {
		v := syntheticFloat32(n, salt)
		salt++
		return v
	}
	tensors := map[string]safetensors.Tensor{
		"transformer.wte.weight":                                   bf16TensorVals(next(vocab*hidden), vocab, hidden),
		"transformer.norm_f.weight":                                bf16Ones(hidden),
		"lm_head.weight":                                           bf16TensorVals(next(vocab*hidden), vocab, hidden),
		"transformer.blocks.0.norm_attn_norm.norm_1.weight":        bf16Ones(hidden),
		"transformer.blocks.0.norm_attn_norm.norm_2.weight":        bf16Ones(hidden),
		"transformer.blocks.0.norm_attn_norm.attn.Wqkv.weight":     bf16TensorVals(next((heads+2*kvHeads)*headDim*hidden), (heads+2*kvHeads)*headDim, hidden),
		"transformer.blocks.0.norm_attn_norm.attn.out_proj.weight": bf16TensorVals(next(hidden*hidden), hidden, hidden),
		"transformer.blocks.0.ffn.router.layer.weight":             bf16TensorVals(next(experts*hidden), experts, hidden),
		"transformer.blocks.0.ffn.experts.mlp.w1":                  bf16TensorVals(next(experts*expertFF*hidden), experts, expertFF, hidden),
		"transformer.blocks.0.ffn.experts.mlp.v1":                  bf16TensorVals(next(experts*expertFF*hidden), experts, expertFF, hidden),
		"transformer.blocks.0.ffn.experts.mlp.w2":                  bf16TensorVals(next(experts*hidden*expertFF), experts, hidden, expertFF),
	}
	return writeCheckpointDir(t, zooDBRXBF16Config, tensors)
}

// zooMixtralQuantConfig is a small Mixtral shape sized for clean 4-bit affine geometry
// (hidden_size/intermediate_size both equal to the group size, 32 — the metallib's shipped affine_qmv
// kernels are group-size-specific, and 32 is the group size the existing quant test suite already
// uses, e.g. arch_quant_session_test.go) AND headDim 32 (hidden_size 64 / num_attention_heads 2) —
// the paged SDPA kernel's floor (see zooMixtralBF16Config).
// hidden_act (#63) matches every real Mixtral checkpoint's declared "silu" — this fixture now
// genuinely exercises moeBlockQuantAfterRouterWithDeviceIndexBufferPooled's SiLU gate (the SAME
// break-out quant funnel the real OLMoE checkpoint decodes through) instead of silently running
// gemma4's GELU by omission; the generated ids change accordingly (no hardcoded expectation to
// update — the test asserts vocab range + determinism only).
const zooMixtralQuantConfig = `{"model_type":"mixtral","hidden_size":64,"intermediate_size":32,"num_hidden_layers":1,` +
	`"num_attention_heads":2,"num_key_value_heads":1,"num_local_experts":2,"num_experts_per_tok":1,` +
	`"vocab_size":32,"rms_norm_eps":1e-5,"rope_theta":10000,"tie_word_embeddings":false,"hidden_act":"silu"}`

// writeZooMixtralQuantDir writes a fully 4-bit-quantised Mixtral checkpoint — embed/attention/
// router/lm_head AND every per-expert w1/w2/w3 triple affine-packed via packAffineQuant (pure Go,
// self-consistent with this package's own dequantiser — see quantWeightFixture's doc). Quantising
// the embed routes the WHOLE model through LoadDir's quant path (quantised(lm) reads Embed.Quantised()).
// The per-expert quant triples prove gap (b): packExperts must pack .scales/.biases alongside
// .weight for a quantised checkpoint to serve at all — before that fix, LoadLinear would find no
// packed scales/biases tensor for the synthesised experts_packed.* role and the layer would load as
// an (incorrectly) unquantised or absent expert weight.
func writeZooMixtralQuantDir(t *testing.T) string {
	t.Helper()
	const hidden, ff, vocab, heads, kvHeads, headDim, experts, gs, bits = 64, 32, 32, 2, 1, 32, 2, 32, 4
	salt := 1
	mkNorm := func(n int) safetensors.Tensor {
		out := bf16TensorVals(syntheticFloat32(n, salt), n)
		salt++
		return out
	}
	set3 := func(tensors map[string]safetensors.Tensor, prefix string, outDim, inDim int) {
		packed, scales, biases := quantizeProj(t, outDim, inDim, gs, bits, salt)
		salt++
		tensors[prefix+".weight"] = safetensors.Tensor{Dtype: "U32", Shape: []int{outDim, inDim * bits / 32}, Data: packed}
		tensors[prefix+".scales"] = safetensors.Tensor{Dtype: "BF16", Shape: []int{outDim, inDim / gs}, Data: scales}
		tensors[prefix+".biases"] = safetensors.Tensor{Dtype: "BF16", Shape: []int{outDim, inDim / gs}, Data: biases}
	}
	tensors := map[string]safetensors.Tensor{
		"model.norm.weight":                              mkNorm(hidden),
		"model.layers.0.input_layernorm.weight":          mkNorm(hidden),
		"model.layers.0.post_attention_layernorm.weight": mkNorm(hidden),
	}
	set3(tensors, "model.embed_tokens", vocab, hidden)
	set3(tensors, "lm_head", vocab, hidden)
	set3(tensors, "model.layers.0.self_attn.q_proj", heads*headDim, hidden)
	set3(tensors, "model.layers.0.self_attn.k_proj", kvHeads*headDim, hidden)
	set3(tensors, "model.layers.0.self_attn.v_proj", kvHeads*headDim, hidden)
	set3(tensors, "model.layers.0.self_attn.o_proj", hidden, heads*headDim)
	set3(tensors, "model.layers.0.block_sparse_moe.gate", experts, hidden)
	for e := range experts {
		prefix := core.Sprintf("model.layers.0.block_sparse_moe.experts.%d", e)
		set3(tensors, prefix+".w1", ff, hidden)
		set3(tensors, prefix+".w3", ff, hidden)
		set3(tensors, prefix+".w2", hidden, ff)
	}
	return writeCheckpointDir(t, zooMixtralQuantConfig, tensors)
}

// buildZooBF16Session loads dir through the REAL factory parse/assemble (model.Load) and the REAL
// loadedToBF16 + buildShardBuffers + newArchSessionShards LoadDir itself calls, then patches in the
// ONE missing wire load_shared.go doesn't make yet — see this file's header doc and moeLoadedToBF16.
func buildZooBF16Session(t *testing.T, dir string, maxLen int) *ArchSession {
	t.Helper()
	lm, dm, err := model.Load(dir)
	if err != nil {
		t.Fatalf("model.Load: %v", err)
	}
	sb, err := buildShardBuffers(dm)
	if err != nil {
		_ = dm.Close()
		t.Fatalf("buildShardBuffers: %v", err)
	}
	g := loadedToBF16(lm)
	moeLayers := 0
	for i := range lm.Layers {
		if lm.Layers[i].MoE != nil {
			g.Layers[i].MoE = moeLoadedToBF16(lm.Layers[i].MoE, lm.Arch)
			moeLayers++
		}
	}
	if moeLayers == 0 {
		t.Fatal("no MoE layers assembled — fixture or arch registration is wrong")
	}
	sess, err := newArchSessionShards(g, lm.Arch, maxLen, sb)
	if err != nil {
		_ = sb.Close()
		t.Fatalf("newArchSessionShards: %v (owned/zoo-shaped MoE weights must bind and decode)", err)
	}
	sess.shards = sb
	return sess
}

// TestFactoryLoadMixtralBF16_Generate_Good is the bf16 end-to-end serve receipt for a llama-family
// zoo MoE arch with NO shared expert and NO local dense MLP (mixtral): factory-parsed, decoded on
// metal, deterministic, in-vocab, twice.
func TestFactoryLoadMixtralBF16_Generate_Good(t *testing.T) {
	if os.Getenv(MetallibPathEnv) == "" {
		t.Skip("metallib not set")
	}
	dir := writeZooMixtralBF16Dir(t)
	const vocab, n = 32, 4
	cycle := func() []int32 {
		sess := buildZooBF16Session(t, dir, 16)
		out, err := sess.Generate([]int32{1, 5, 3}, n, -1)
		if err != nil {
			t.Fatalf("Generate: %v", err)
		}
		if len(out) != n {
			t.Fatalf("Generate returned %d ids, want %d", len(out), n)
		}
		for i, id := range out {
			if id < 0 || id >= vocab {
				t.Fatalf("generated id[%d] = %d outside vocab [0,%d)", i, id, vocab)
			}
		}
		if err := sess.Close(); err != nil {
			t.Fatalf("session Close: %v", err)
		}
		return out
	}
	out1, out2 := cycle(), cycle()
	for i := range out1 {
		if out1[i] != out2[i] {
			t.Fatalf("cycle outputs diverged (%v vs %v) — bf16 zoo MoE Generate is not deterministic", out1, out2)
		}
	}
	t.Logf("mixtral-shaped bf16 MoE checkpoint served through the factory route: ids %v twice", out1)
}

// TestFactoryLoadDBRXBF16_Generate_Good is the bf16 end-to-end serve receipt for DBRX's fused
// per-role expert tensors (NormalizeWeights' slice+transpose, then packExperts) reaching a real
// Generate, proving the SAME zoo shape fix a second, structurally distinct arch package.
func TestFactoryLoadDBRXBF16_Generate_Good(t *testing.T) {
	if os.Getenv(MetallibPathEnv) == "" {
		t.Skip("metallib not set")
	}
	dir := writeZooDBRXBF16Dir(t)
	const vocab, n = 32, 4
	cycle := func() []int32 {
		sess := buildZooBF16Session(t, dir, 16)
		out, err := sess.Generate([]int32{1, 5, 3}, n, -1)
		if err != nil {
			t.Fatalf("Generate: %v", err)
		}
		if len(out) != n {
			t.Fatalf("Generate returned %d ids, want %d", len(out), n)
		}
		for i, id := range out {
			if id < 0 || id >= vocab {
				t.Fatalf("generated id[%d] = %d outside vocab [0,%d)", i, id, vocab)
			}
		}
		if err := sess.Close(); err != nil {
			t.Fatalf("session Close: %v", err)
		}
		return out
	}
	out1, out2 := cycle(), cycle()
	for i := range out1 {
		if out1[i] != out2[i] {
			t.Fatalf("cycle outputs diverged (%v vs %v) — bf16 zoo MoE Generate is not deterministic", out1, out2)
		}
	}
	t.Logf("dbrx-shaped bf16 MoE checkpoint served through the factory route: ids %v twice", out1)
}

// TestFactoryLoadMixtralQuant_Generate_Good is the quantised end-to-end serve receipt: gap (b)'s
// packExperts scales/biases packing proven by a REAL 4-bit Mixtral checkpoint reaching Generate
// through the literal, unmodified LoadDir — the quant route needed no upstream conversion fix
// (load_shared.go's loadedToQuant already wires LoadedMoE onto the native quant struct via
// moeToQuant), only the decode-shape + packExperts fixes this change makes.
func TestFactoryLoadMixtralQuant_Generate_Good(t *testing.T) {
	if os.Getenv(MetallibPathEnv) == "" {
		t.Skip("metallib not set")
	}
	dir := writeZooMixtralQuantDir(t)
	const vocab, n = 32, 4
	cycle := func() []int32 {
		sess, err := LoadDir(dir, 16)
		if err != nil {
			t.Fatalf("LoadDir: %v (quantised packExperts scales/biases must pack and bind — this is the #59 wall)", err)
		}
		out, err := sess.Generate([]int32{1, 5, 3}, n, -1)
		if err != nil {
			t.Fatalf("Generate: %v", err)
		}
		if len(out) != n {
			t.Fatalf("Generate returned %d ids, want %d", len(out), n)
		}
		for i, id := range out {
			if id < 0 || id >= vocab {
				t.Fatalf("generated id[%d] = %d outside vocab [0,%d)", i, id, vocab)
			}
		}
		if err := sess.Close(); err != nil {
			t.Fatalf("session Close: %v", err)
		}
		return out
	}
	out1, out2 := cycle(), cycle()
	for i := range out1 {
		if out1[i] != out2[i] {
			t.Fatalf("cycle outputs diverged (%v vs %v) — quantised zoo MoE Generate is not deterministic", out1, out2)
		}
	}
	t.Logf("mixtral-shaped 4-bit quantised MoE checkpoint served through LoadDir (the unmodified factory route): ids %v twice", out1)
}

// zooQwenMoEBF16Config is a bf16 Qwen2-MoE-shaped checkpoint: 1 layer, 2 experts, top-1, WITH an
// always-on shared expert whose intermediate size (20) deliberately differs from the routed experts'
// (12) — mirroring the real Qwen1.5-MoE-A2.7B ratio (moe_intermediate_size=1408 vs
// shared_expert_intermediate_size=5632, qwenmoe/weights.go's #57 doc) — the shared-expert gap this
// change closes on the bf16 side. hidden_size 64 / num_attention_heads 2 gives headDim 32 — the paged
// SDPA kernel's floor (see zooMixtralBF16Config).
const zooQwenMoEBF16Config = `{"model_type":"qwen2_moe","hidden_size":64,"intermediate_size":12,"moe_intermediate_size":12,` +
	`"shared_expert_intermediate_size":20,"num_hidden_layers":1,"num_attention_heads":2,"num_key_value_heads":1,` +
	`"head_dim":32,"num_experts":2,"num_experts_per_tok":1,"vocab_size":32,"rms_norm_eps":1e-5,"rope_theta":10000,` +
	`"norm_topk_prob":false,"tie_word_embeddings":false}`

// writeZooQwenMoEBF16Dir writes a small bf16 Qwen2-MoE checkpoint through the REAL HF tensor layout
// (model.layers.0.mlp.{gate,experts.N.*,shared_expert.*,shared_expert_gate}) — qwenmoe's
// FactoryWeightNames/packExperts (weights.go) do the real name mapping/packing, exactly the zoo
// mixtral/dbrx fixtures' pattern for a third arch package.
//
// zeroShared writes an all-zero shared-expert SwiGLU (gate/up/down; the σ gate stays bound and real,
// and every OTHER tensor — attention, router, routed experts, embeddings — is byte-identical to the
// zeroShared=false build, same salt sequence). Since GELU(0)=0, an all-zero gate weight forces the
// WHOLE shared branch's numeric contribution to zero regardless of up/down: comparing Generate()
// across the two builds isolates the shared branch's effect on decode output
// (TestFactoryLoadQwenMoEBF16_SharedExpertContributionIsLive_Good).
func writeZooQwenMoEBF16Dir(t *testing.T, zeroShared bool) string {
	t.Helper()
	const hidden, expertFF, sharedFF, vocab, heads, kvHeads, headDim, experts = 64, 12, 20, 32, 2, 1, 32, 2
	salt := 1
	next := func(n int) []float32 {
		v := syntheticFloat32(n, salt)
		salt++
		return v
	}
	tensors := map[string]safetensors.Tensor{
		"model.embed_tokens.weight":                      bf16TensorVals(next(vocab*hidden), vocab, hidden),
		"model.norm.weight":                              bf16Ones(hidden),
		"lm_head.weight":                                 bf16TensorVals(next(vocab*hidden), vocab, hidden),
		"model.layers.0.input_layernorm.weight":          bf16Ones(hidden),
		"model.layers.0.post_attention_layernorm.weight": bf16Ones(hidden),
		"model.layers.0.self_attn.q_proj.weight":         bf16TensorVals(next(heads*headDim*hidden), heads*headDim, hidden),
		"model.layers.0.self_attn.k_proj.weight":         bf16TensorVals(next(kvHeads*headDim*hidden), kvHeads*headDim, hidden),
		"model.layers.0.self_attn.v_proj.weight":         bf16TensorVals(next(kvHeads*headDim*hidden), kvHeads*headDim, hidden),
		"model.layers.0.self_attn.o_proj.weight":         bf16TensorVals(next(hidden*heads*headDim), hidden, heads*headDim),
		"model.layers.0.mlp.gate.weight":                 bf16TensorVals(next(experts*hidden), experts, hidden),
		"model.layers.0.mlp.shared_expert_gate.weight":   bf16TensorVals(next(hidden), 1, hidden),
	}
	for e := range experts {
		prefix := core.Sprintf("model.layers.0.mlp.experts.%d", e)
		tensors[prefix+".gate_proj.weight"] = bf16TensorVals(next(expertFF*hidden), expertFF, hidden)
		tensors[prefix+".up_proj.weight"] = bf16TensorVals(next(expertFF*hidden), expertFF, hidden)
		tensors[prefix+".down_proj.weight"] = bf16TensorVals(next(hidden*expertFF), hidden, expertFF)
	}
	// Always consume the SAME salt sequence regardless of zeroShared, so every other tensor above stays
	// byte-identical between the two builds — the shared-expert SwiGLU is the ONLY delta.
	sharedGate, sharedUp, sharedDown := next(sharedFF*hidden), next(sharedFF*hidden), next(hidden*sharedFF)
	if zeroShared {
		sharedGate = make([]float32, sharedFF*hidden)
		sharedUp = make([]float32, sharedFF*hidden)
		sharedDown = make([]float32, hidden*sharedFF)
	}
	tensors["model.layers.0.mlp.shared_expert.gate_proj.weight"] = bf16TensorVals(sharedGate, sharedFF, hidden)
	tensors["model.layers.0.mlp.shared_expert.up_proj.weight"] = bf16TensorVals(sharedUp, sharedFF, hidden)
	tensors["model.layers.0.mlp.shared_expert.down_proj.weight"] = bf16TensorVals(sharedDown, hidden, sharedFF)
	return writeCheckpointDir(t, zooQwenMoEBF16Config, tensors)
}

// TestFactoryLoadQwenMoEBF16_Generate_Good is the bf16 end-to-end serve receipt for a qwen-shaped MoE
// arch WITH an always-on shared expert at a DISTINCT width from the routed experts (SharedDFF=20 vs
// ExpertDFF=12) — the gap MoELayerWeights' SharedGateW/UpW/DownW/SigmoidW/SharedDFF fields and
// moeBlockBF16AfterRouterWithBufferPooled's shared branch close: factory-parsed, decoded on metal,
// deterministic, in-vocab, twice.
func TestFactoryLoadQwenMoEBF16_Generate_Good(t *testing.T) {
	if os.Getenv(MetallibPathEnv) == "" {
		t.Skip("metallib not set")
	}
	dir := writeZooQwenMoEBF16Dir(t, false)
	const vocab, n = 32, 4
	cycle := func() []int32 {
		sess := buildZooBF16Session(t, dir, 16)
		out, err := sess.Generate([]int32{1, 5, 3}, n, -1)
		if err != nil {
			t.Fatalf("Generate: %v", err)
		}
		if len(out) != n {
			t.Fatalf("Generate returned %d ids, want %d", len(out), n)
		}
		for i, id := range out {
			if id < 0 || id >= vocab {
				t.Fatalf("generated id[%d] = %d outside vocab [0,%d)", i, id, vocab)
			}
		}
		if err := sess.Close(); err != nil {
			t.Fatalf("session Close: %v", err)
		}
		return out
	}
	out1, out2 := cycle(), cycle()
	for i := range out1 {
		if out1[i] != out2[i] {
			t.Fatalf("cycle outputs diverged (%v vs %v) — bf16 qwenmoe shared-expert Generate is not deterministic", out1, out2)
		}
	}
	t.Logf("qwenmoe-shaped bf16 MoE checkpoint (distinct-width shared expert) served through the factory route: ids %v twice", out1)
}

// TestFactoryLoadQwenMoEBF16_SharedExpertContributionIsLive_Good is the liveness receipt: the SAME
// qwenmoe-shaped bf16 checkpoint with its shared-expert SwiGLU weights zeroed out
// (writeZooQwenMoEBF16Dir's zeroShared) must Generate a DIFFERENT token sequence than the real-weights
// checkpoint — proving the shared branch's contribution actually reaches the decoded output, rather
// than being silently dropped (the bug this change closes) or computed-and-discarded (decorative).
func TestFactoryLoadQwenMoEBF16_SharedExpertContributionIsLive_Good(t *testing.T) {
	if os.Getenv(MetallibPathEnv) == "" {
		t.Skip("metallib not set")
	}
	const n = 6
	generate := func(dir string) []int32 {
		sess := buildZooBF16Session(t, dir, 16)
		out, err := sess.Generate([]int32{1, 5, 3}, n, -1)
		if err != nil {
			t.Fatalf("Generate: %v", err)
		}
		if err := sess.Close(); err != nil {
			t.Fatalf("session Close: %v", err)
		}
		return out
	}
	withShared := generate(writeZooQwenMoEBF16Dir(t, false))
	zeroed := generate(writeZooQwenMoEBF16Dir(t, true))
	same := len(withShared) == len(zeroed)
	if same {
		for i := range withShared {
			if withShared[i] != zeroed[i] {
				same = false
				break
			}
		}
	}
	if same {
		t.Fatalf("Generate output identical with real (%v) vs zeroed (%v) shared-expert weights — the shared branch is not reaching the decoded output", withShared, zeroed)
	}
	t.Logf("shared-expert contribution is live: real weights %v vs zeroed weights %v diverge", withShared, zeroed)
}

// zooGraniteMoEBF16Config is a bf16 GraniteMoE-shaped checkpoint: 1 layer, 2 experts, top-1, with the
// checkpoint-NATIVE fused [gate‖up] expert tensor (block_sparse_moe.input_linear) — the fused-ExpGateUp
// gap this change closes on the bf16 side (moeBlockBF16AfterRouterWithBufferPooled previously only read
// the split ExpGateW/ExpUpW layout). hidden_size 64 / num_attention_heads 2 gives headDim 32 — the
// paged SDPA kernel's floor (see zooMixtralBF16Config). Every scalar granitemoe.Config.Arch requires
// strictly positive (logits_scaling/residual_multiplier/embedding_multiplier/attention_multiplier) is
// set, unlike qwenmoe/mixtral's more lenient defaulting.
// hidden_act:"silu" below predates #63 — granitemoe.Config.Arch already forwarded it to
// Activation, but moe_block.go's expert combine ignored the field, so it made no numeric
// difference. #63 wires it through (moeLoadedToBF16's UsesSiLU), so this fixture's Generate now
// genuinely runs the SiLU gate; the generated ids change accordingly (no hardcoded expectation to
// update — the test asserts vocab range + determinism only).
const zooGraniteMoEBF16Config = `{"model_type":"granitemoe","hidden_size":64,"intermediate_size":12,"num_hidden_layers":1,` +
	`"num_attention_heads":2,"num_key_value_heads":1,"num_local_experts":2,"num_experts_per_tok":1,` +
	`"vocab_size":32,"rms_norm_eps":1e-5,"rope_theta":10000,"tie_word_embeddings":false,"hidden_act":"silu",` +
	`"logits_scaling":1,"residual_multiplier":1,"embedding_multiplier":1,"attention_multiplier":0.176}`

// writeZooGraniteMoEBF16Dir writes a small bf16 GraniteMoE checkpoint in the real checkpoint-native
// fused layout (block_sparse_moe.{router.layer,input_linear,output_linear} — ONE 3-D tensor per role
// covering every expert, no per-expert synthesis needed; granitemoe.FactoryWeightNames points
// ExpGateUp/ExpDown straight at them) — mirrors granitemoe/load_test.go's own tinyWeights() shapes,
// scaled up to headDim 32 for the paged SDPA kernel.
func writeZooGraniteMoEBF16Dir(t *testing.T) string {
	t.Helper()
	const hidden, ff, vocab, heads, kvHeads, headDim, experts = 64, 12, 32, 2, 1, 32, 2
	salt := 1
	next := func(n int) []float32 {
		v := syntheticFloat32(n, salt)
		salt++
		return v
	}
	tensors := map[string]safetensors.Tensor{
		"model.embed_tokens.weight":                            bf16TensorVals(next(vocab*hidden), vocab, hidden),
		"model.norm.weight":                                    bf16Ones(hidden),
		"lm_head.weight":                                       bf16TensorVals(next(vocab*hidden), vocab, hidden),
		"model.layers.0.input_layernorm.weight":                bf16Ones(hidden),
		"model.layers.0.post_attention_layernorm.weight":       bf16Ones(hidden),
		"model.layers.0.self_attn.q_proj.weight":               bf16TensorVals(next(heads*headDim*hidden), heads*headDim, hidden),
		"model.layers.0.self_attn.k_proj.weight":               bf16TensorVals(next(kvHeads*headDim*hidden), kvHeads*headDim, hidden),
		"model.layers.0.self_attn.v_proj.weight":               bf16TensorVals(next(kvHeads*headDim*hidden), kvHeads*headDim, hidden),
		"model.layers.0.self_attn.o_proj.weight":               bf16TensorVals(next(hidden*heads*headDim), hidden, heads*headDim),
		"model.layers.0.block_sparse_moe.router.layer.weight":  bf16TensorVals(next(experts*hidden), experts, hidden),
		"model.layers.0.block_sparse_moe.input_linear.weight":  bf16TensorVals(next(experts*2*ff*hidden), experts, 2*ff, hidden),
		"model.layers.0.block_sparse_moe.output_linear.weight": bf16TensorVals(next(experts*hidden*ff), experts, hidden, ff),
	}
	return writeCheckpointDir(t, zooGraniteMoEBF16Config, tensors)
}

// TestFactoryLoadGraniteMoEBF16_Generate_Good is the bf16 end-to-end serve receipt for a
// checkpoint-native FUSED [gate‖up] expert tensor — the gap MoELayerWeights.ExpGateUpW and
// moeBlockBF16AfterRouterWithBufferPooled's offset-split read close: factory-parsed, decoded on metal,
// deterministic, in-vocab, twice.
func TestFactoryLoadGraniteMoEBF16_Generate_Good(t *testing.T) {
	if os.Getenv(MetallibPathEnv) == "" {
		t.Skip("metallib not set")
	}
	dir := writeZooGraniteMoEBF16Dir(t)
	const vocab, n = 32, 4
	cycle := func() []int32 {
		sess := buildZooBF16Session(t, dir, 16)
		out, err := sess.Generate([]int32{1, 5, 3}, n, -1)
		if err != nil {
			t.Fatalf("Generate: %v", err)
		}
		if len(out) != n {
			t.Fatalf("Generate returned %d ids, want %d", len(out), n)
		}
		for i, id := range out {
			if id < 0 || id >= vocab {
				t.Fatalf("generated id[%d] = %d outside vocab [0,%d)", i, id, vocab)
			}
		}
		if err := sess.Close(); err != nil {
			t.Fatalf("session Close: %v", err)
		}
		return out
	}
	out1, out2 := cycle(), cycle()
	for i := range out1 {
		if out1[i] != out2[i] {
			t.Fatalf("cycle outputs diverged (%v vs %v) — bf16 granitemoe fused-ExpGateUp Generate is not deterministic", out1, out2)
		}
	}
	t.Logf("granitemoe-shaped bf16 MoE checkpoint (fused ExpGateUp) served through the factory route: ids %v twice", out1)
}

// TestMoEActivationWiring_UsesSiLU pins #63's activation wiring at its construction site: both
// moeLoadedToBF16 (bf16, moe_block.go) and moeToQuant (quant, load_shared.go) resolve
// UsesSiLU from arch.Activation via the SAME selector the dense-FFN/ICB paths already use
// (projector.go's ffnUsesSiLU). gemma4 never sets Activation (model/arch/google/gemma3's config has
// no hidden_act field at all) — the unset/zero-value case MUST stay GELU, exactly the guarantee
// encMoEBlockQuantDevice, moeBlockQuantAfterRouterWithDeviceIndexBufferPooled and
// moeBlockBF16AfterRouterWithBufferPooled's emitGelu/emitGate closures rely on for gemma4's
// byte-for-byte output. mixtral/dbrx/olmoe declare "silu" and must flip to SiLU.
func TestMoEActivationWiring_UsesSiLU(t *testing.T) {
	bf16GELU := moeLoadedToBF16(&model.LoadedMoE{}, model.Arch{})
	if bf16GELU == nil || bf16GELU.UsesSiLU {
		t.Fatalf("moeLoadedToBF16(unset Activation).UsesSiLU = %+v, want false (gemma4's default must stay GELU)", bf16GELU)
	}
	bf16SiLU := moeLoadedToBF16(&model.LoadedMoE{}, model.Arch{Activation: "silu"})
	if bf16SiLU == nil || !bf16SiLU.UsesSiLU {
		t.Fatalf("moeLoadedToBF16(Activation silu).UsesSiLU = %+v, want true (mixtral/dbrx/olmoe)", bf16SiLU)
	}
	quantGELU := moeToQuant(&model.LoadedMoE{}, model.Arch{})
	if quantGELU == nil || quantGELU.UsesSiLU {
		t.Fatalf("moeToQuant(unset Activation).UsesSiLU = %+v, want false (gemma4's default must stay GELU)", quantGELU)
	}
	quantSiLU := moeToQuant(&model.LoadedMoE{}, model.Arch{Activation: "silu"})
	if quantSiLU == nil || !quantSiLU.UsesSiLU {
		t.Fatalf("moeToQuant(Activation silu).UsesSiLU = %+v, want true (mixtral/dbrx/olmoe)", quantSiLU)
	}
}
