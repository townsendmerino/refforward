package main

import (
	"encoding/binary"
	"fmt"
	"math"
	"strings"
)

// audioKind identifies which audio tower, ASR encoder/decoder, or multimodal
// audio pipeline `refforward audio` loads and runs.
type audioKind string

const (
	akindWhisper        audioKind = "whisper"
	akindWhisperDecoder audioKind = "whisper_decoder"
	akindQwen3ASR       audioKind = "qwen3_asr"
	akindVoxtral        audioKind = "voxtral"
	akindGemma4Audio    audioKind = "gemma4_audio"
)

var validAudioKinds = map[audioKind]bool{
	akindWhisper:        true,
	akindWhisperDecoder: true,
	akindQwen3ASR:       true,
	akindVoxtral:        true,
	akindGemma4Audio:    true,
}

// audioQuantity identifies a computed quantity emitted by `refforward audio`.
type audioQuantity string

const (
	aqtyEnc         audioQuantity = "enc"
	aqtyLogits      audioQuantity = "logits"
	aqtyGreedy      audioQuantity = "greedy"
	aqtyLogitRMS    audioQuantity = "logit_rms"
	aqtyLogitAbsMax audioQuantity = "logit_absmax"
	aqtyTower       audioQuantity = "tower"
	aqtyOut         audioQuantity = "out"
	aqtyEmbeds      audioQuantity = "embeds"
	aqtyEmbedRMS    audioQuantity = "embed_rms"
	aqtyTextLogits  audioQuantity = "text_logits"
	aqtyTextCont    audioQuantity = "text_cont"
	aqtyClipLogits  audioQuantity = "clip_logits"
	aqtyClipCont    audioQuantity = "clip_cont"
	aqtyNSoft       audioQuantity = "n_soft"
	aqtySub         audioQuantity = "sub"
	aqtyBlocks      audioQuantity = "blocks"
	aqtyEmbed       audioQuantity = "embed"
)

var validAudioQuantities = map[audioQuantity]bool{
	aqtyEnc:         true,
	aqtyLogits:      true,
	aqtyGreedy:      true,
	aqtyLogitRMS:    true,
	aqtyLogitAbsMax: true,
	aqtyTower:       true,
	aqtyOut:         true,
	aqtyEmbeds:      true,
	aqtyEmbedRMS:    true,
	aqtyTextLogits:  true,
	aqtyTextCont:    true,
	aqtyClipLogits:  true,
	aqtyClipCont:    true,
	aqtyNSoft:       true,
	aqtySub:         true,
	aqtyBlocks:      true,
	aqtyEmbed:       true,
}

func defaultAudioEmit(kind audioKind) string {
	switch kind {
	case akindWhisper:
		return "enc.f32=enc"
	case akindWhisperDecoder:
		return "logits.f32=logits,greedy.json=greedy,logit_rms=logit_rms,logit_absmax=logit_absmax"
	case akindQwen3ASR:
		return "tower.f32=tower,out.f32=out,text.logits.f32=text_logits,text.cont.json=text_cont,logits.f32=clip_logits,cont.json=clip_cont"
	case akindVoxtral:
		return "embeds.f32=embeds,embed_rms=embed_rms"
	case akindGemma4Audio:
		return "n_soft=n_soft,sub=sub,blocks=blocks,tower=tower,embed=embed"
	default:
		return ""
	}
}

// audioEmitSpec maps one output field or zip member name/suffix to the audio
// quantity to compute.
type audioEmitSpec struct {
	Name     string
	Quantity audioQuantity
}

// parseAudioEmitSpec parses a comma-separated list of name=quantity pairs for `audio -emit`.
func parseAudioEmitSpec(s string) ([]audioEmitSpec, error) {
	if strings.TrimSpace(s) == "" {
		return nil, fmt.Errorf("-emit must specify at least one name=quantity pair")
	}
	seen := make(map[string]bool)
	var specs []audioEmitSpec
	for part := range strings.SplitSeq(s, ",") {
		part = strings.TrimSpace(part)
		if part == "" {
			return nil, fmt.Errorf("empty entry in -emit %q", s)
		}
		name, rawQty, ok := strings.Cut(part, "=")
		if !ok {
			return nil, fmt.Errorf("invalid -emit entry %q: expected name=quantity", part)
		}
		name = strings.TrimSpace(name)
		qty := audioQuantity(strings.TrimSpace(rawQty))
		if name == "" {
			return nil, fmt.Errorf("empty field name in -emit entry %q", part)
		}
		if qty == "" {
			return nil, fmt.Errorf("empty quantity in -emit entry %q", part)
		}
		if seen[name] {
			return nil, fmt.Errorf("duplicate field name %q in -emit", name)
		}
		if !validAudioQuantities[qty] {
			return nil, fmt.Errorf("unknown -emit quantity %q for field %q", qty, name)
		}
		seen[name] = true
		specs = append(specs, audioEmitSpec{Name: name, Quantity: qty})
	}
	return specs, nil
}

func encodeF32LE(xs []float64) []byte {
	out := make([]byte, len(xs)*4)
	for i, v := range xs {
		binary.LittleEndian.PutUint32(out[4*i:], math.Float32bits(float32(v)))
	}
	return out
}

func decodeF32LE(b []byte) ([]float64, error) {
	if len(b)%4 != 0 {
		return nil, fmt.Errorf("float32 buffer byte length %d is not a multiple of 4", len(b))
	}
	out := make([]float64, len(b)/4)
	for i := range out {
		out[i] = float64(math.Float32frombits(binary.LittleEndian.Uint32(b[4*i:])))
	}
	return out, nil
}

func rmsFloat64(xs []float64) float64 {
	if len(xs) == 0 {
		return 0
	}
	var sumSq float64
	for _, v := range xs {
		sumSq += float64(v * v)
	}
	return math.Sqrt(sumSq / float64(len(xs)))
}

func absMaxFloat64(xs []float64) float64 {
	var mx float64
	for _, v := range xs {
		mx = max(mx, math.Abs(v))
	}
	return mx
}
