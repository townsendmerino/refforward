// C14: llama-nsa, a Llama decoder whose self-attention is Native Sparse
// Attention (NSA): three causal branches per query position, each scaled by its
// own sigmoid gate and summed.
//
//	compressed  softmax over the mean-pooled keys of the completed blocks of
//	            block_size tokens
//	selected    softmax over the tokens of the block_counts blocks the compressed
//	            branch scored highest, the query's own block always among them
//	sliding     softmax over the last window_size tokens
//
// The config class is LlamaNSAConfig, shipped as custom code with the released
// checkpoint (Hugging Face Hub, zen-E/NSA-1B, configuration_llama_nsa.py at
// revision 3dc3694d2f873820122b094276ae626a44f00a36): LlamaConfig's keys and
// defaults plus block_size=64, block_counts=16, window_size=512 and
// inference_mode="sparse". Class defaults quoted here are that file's.

package config

import "fmt"

// NSAConfig holds the Native Sparse Attention settings of a llama-nsa decoder.
// The zero value means the family does not use NSA.
type NSAConfig struct {
	// BlockSize is the number of tokens in one block, for both the compressed
	// and the selected branch (the reference uses one block_size for both).
	BlockSize int
	// BlockCounts is the number of blocks the selected branch reads per query;
	// fewer when the sequence has fewer blocks.
	BlockCounts int
	// WindowSize is the sliding-window branch's width in tokens. Zero turns the
	// branch off, as the reference's "if window_size > 0" does.
	WindowSize int
}

// Enabled reports whether the decoder uses Native Sparse Attention.
func (c NSAConfig) Enabled() bool { return c.BlockSize > 0 }

// resolveNSAFields reads the NSA keys of a llama-nsa config, rejects the
// options that are not implemented, and refuses the NSA keys on every other
// family.
func resolveNSAFields(data []byte, raw *rawLlamaConfig) (NSAConfig, error) {
	if raw.ModelType != "llama-nsa" {
		switch {
		case raw.BlockSize != nil:
			return NSAConfig{}, fmt.Errorf("block_size is only implemented for llama-nsa, not %q", raw.ModelType)
		case raw.BlockCounts != nil:
			return NSAConfig{}, fmt.Errorf("block_counts is only implemented for llama-nsa, not %q", raw.ModelType)
		case raw.WindowSize != nil:
			return NSAConfig{}, fmt.Errorf("window_size is only implemented for llama-nsa, not %q", raw.ModelType)
		case raw.InferenceMode != nil:
			return NSAConfig{}, fmt.Errorf("inference_mode is only implemented for llama-nsa, not %q", raw.ModelType)
		}
		return NSAConfig{}, nil
	}

	// An absent key takes the class default. An explicit null does not: the
	// class would hand None to the attention kernel.
	for _, key := range []string{"block_size", "block_counts", "window_size"} {
		if _, null := topLevelKey(data, key); null {
			return NSAConfig{}, fmt.Errorf("%s is null", key)
		}
	}
	cfg := NSAConfig{
		BlockSize:   optInt(raw.BlockSize, 64),
		BlockCounts: optInt(raw.BlockCounts, 16),
		WindowSize:  optInt(raw.WindowSize, 512),
	}
	switch {
	case cfg.BlockSize <= 0:
		return NSAConfig{}, fmt.Errorf("block_size must be positive, got %d", cfg.BlockSize)
	case cfg.BlockCounts <= 0:
		return NSAConfig{}, fmt.Errorf("block_counts must be positive, got %d", cfg.BlockCounts)
	case cfg.WindowSize < 0:
		return NSAConfig{}, fmt.Errorf("window_size must be non-negative, got %d", cfg.WindowSize)
	}
	// The reference states the selection twice and the two disagree unless
	// block_counts is a power of two: ops/naive.py reads block_counts blocks,
	// and the Triton kernel the model calls (ops/parallel.py, parallel_nsa_topk)
	// rounds the count up to the next power of two and reads that many.
	if cfg.BlockCounts&(cfg.BlockCounts-1) != 0 {
		return NSAConfig{}, fmt.Errorf("block_counts=%d is not implemented: the reference's two implementations agree only on a power of two", cfg.BlockCounts)
	}
	// The modeling code stores inference_mode and never reads it; its forward
	// has the sparse path only.
	if raw.InferenceMode != nil && *raw.InferenceMode != "sparse" {
		return NSAConfig{}, fmt.Errorf("inference_mode=%q is not implemented for llama-nsa (only sparse)", *raw.InferenceMode)
	}

	// LlamaNSAConfig keeps these LlamaConfig options with Llama's meaning. No
	// golden reaches them and the family cannot be run here to compare, so they
	// are refused by name instead of being accepted unchecked. qkv_bias is the
	// key of the reference repository's own "nsa" model, not of this class.
	switch {
	case raw.AttentionBias != nil && *raw.AttentionBias:
		return NSAConfig{}, fmt.Errorf("attention_bias=true is not implemented for llama-nsa")
	case raw.QKVBias != nil && *raw.QKVBias:
		return NSAConfig{}, fmt.Errorf("qkv_bias=true is not implemented for llama-nsa")
	case raw.SlidingWindow != nil:
		return NSAConfig{}, fmt.Errorf("sliding_window is not used by llama-nsa (use window_size)")
	case raw.RopeScaling != nil:
		return NSAConfig{}, fmt.Errorf("rope_scaling is not implemented for llama-nsa")
	case len(raw.RopeParameters) > 0 && string(raw.RopeParameters) != "null":
		return NSAConfig{}, fmt.Errorf("rope_parameters is not implemented for llama-nsa (use rope_theta)")
	case raw.PartialRotaryFactor != nil:
		return NSAConfig{}, fmt.Errorf("partial_rotary_factor is not implemented for llama-nsa")
	}
	return cfg, nil
}
