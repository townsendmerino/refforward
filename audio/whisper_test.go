package audio

import (
	"archive/zip"
	"path/filepath"
	"slices"
	"testing"
)

type whisperEncMeta struct {
	Cases []struct {
		Name   string `json:"name"`
		Frames int    `json:"frames"`
		DModel int    `json:"d_model"`
	} `json:"cases"`
}

type whisperDecMeta struct {
	IDs   []int `json:"ids"`
	Start int   `json:"start"`
	Cases []struct {
		Name string `json:"name"`
	} `json:"cases"`
}

func TestAnchorWhisperTinyEncoder(t *testing.T) {
	t.Parallel()
	dir := filepath.Join("..", "testdata", "whisper-tiny-rand")
	m, err := LoadWhisper(dir)
	if err != nil {
		t.Fatalf("LoadWhisper: %v", err)
	}
	defer m.Close()

	zr, err := zip.OpenReader(filepath.Join(dir, "golden.zip"))
	if err != nil {
		t.Fatalf("open golden.zip: %v", err)
	}
	defer zr.Close()

	var meta whisperEncMeta
	readZipJSON(t, &zr.Reader, "meta.json", &meta)
	cfg := m.Config()

	const (
		minCos  = 0.99999
		maxDiff = 2e-4 // the float32 golden is 1.9e-5 (clip6s5) and 1.16e-4 (clip25s) from HF float64, as refforward is
	)
	for _, tc := range meta.Cases {
		t.Run(tc.Name, func(t *testing.T) {
			featsFlat := readZipF32(t, &zr.Reader, tc.Name+".feats.f32")
			feats := reshape2D(featsFlat, cfg.NumMelBins, cfg.MaxSourcePositions*2)
			wantEnc := readZipF32(t, &zr.Reader, tc.Name+".enc.f32")

			gotEnc2D, err := m.Encode(feats)
			if err != nil {
				t.Fatalf("Encode(%s): %v", tc.Name, err)
			}
			if len(gotEnc2D) != tc.Frames || (len(gotEnc2D) > 0 && len(gotEnc2D[0]) != tc.DModel) {
				t.Fatalf("Encode(%s) shape = [%d][%d], want [%d][%d]", tc.Name, len(gotEnc2D), len(gotEnc2D[0]), tc.Frames, tc.DModel)
			}
			gotEnc := flatten2D(gotEnc2D)
			if len(gotEnc) != len(wantEnc) {
				t.Fatalf("len(enc) = %d, want %d", len(gotEnc), len(wantEnc))
			}

			cos := cosine(gotEnc, wantEnc)
			diff := maxAbsDiff(gotEnc, wantEnc)
			t.Logf("whisper-tiny-rand encoder %s: cosine=%.12f max_abs_diff=%.3e", tc.Name, cos, diff)
			if cos < minCos {
				t.Errorf("cosine = %.12f < %.5f (max_abs_diff=%.3e)", cos, minCos, diff)
			}
			if diff > maxDiff {
				t.Errorf("max_abs_diff = %.3e > %.0e (cosine=%.12f)", diff, maxDiff, cos)
			}
		})
	}
}

func TestAnchorWhisperTinyDecoder(t *testing.T) {
	t.Parallel()
	dir := filepath.Join("..", "testdata", "whisper-tiny-rand")
	m, err := LoadWhisper(dir)
	if err != nil {
		t.Fatalf("LoadWhisper: %v", err)
	}
	defer m.Close()

	encZip, err := zip.OpenReader(filepath.Join(dir, "golden.zip"))
	if err != nil {
		t.Fatalf("open golden.zip: %v", err)
	}
	defer encZip.Close()

	decZip, err := zip.OpenReader(filepath.Join(dir, "dec_golden.zip"))
	if err != nil {
		t.Fatalf("open dec_golden.zip: %v", err)
	}
	defer decZip.Close()

	var meta whisperDecMeta
	readZipJSON(t, &decZip.Reader, "meta.json", &meta)
	cfg := m.Config()

	const (
		minCos  = 0.99999
		maxDiff = 5e-5 // the float32 golden is 2.6e-5 from HF float64, as refforward is
	)
	for _, tc := range meta.Cases {
		t.Run(tc.Name, func(t *testing.T) {
			encFlat := readZipF32(t, &encZip.Reader, tc.Name+".enc.f32")
			enc := reshape2D(encFlat, cfg.MaxSourcePositions, cfg.DModel)
			wantLogits := readZipF32(t, &decZip.Reader, tc.Name+".logits.f32")

			var wantGreedy []int
			readZipJSON(t, &decZip.Reader, tc.Name+".greedy.json", &wantGreedy)

			gotLogits2D, err := m.DecodeLogits(meta.IDs, enc)
			if err != nil {
				t.Fatalf("DecodeLogits(%s): %v", tc.Name, err)
			}
			gotLogits := flatten2D(gotLogits2D)
			if len(gotLogits) != len(wantLogits) {
				t.Fatalf("len(logits) = %d, want %d", len(gotLogits), len(wantLogits))
			}

			cos := cosine(gotLogits, wantLogits)
			diff := maxAbsDiff(gotLogits, wantLogits)
			t.Logf("whisper-tiny-rand decoder %s: cosine=%.12f max_abs_diff=%.3e", tc.Name, cos, diff)
			if cos < minCos {
				t.Errorf("cosine = %.12f < %.5f (max_abs_diff=%.3e)", cos, minCos, diff)
			}
			if diff > maxDiff {
				t.Errorf("max_abs_diff = %.3e > %.0e (cosine=%.12f)", diff, maxDiff, cos)
			}

			gotGreedy, err := m.GreedyContinue([]int{meta.Start}, enc, len(wantGreedy))
			if err != nil {
				t.Fatalf("GreedyContinue(%s): %v", tc.Name, err)
			}
			if !slices.Equal(gotGreedy, wantGreedy) {
				t.Errorf("greedy = %v, want %v", gotGreedy, wantGreedy)
			}

			// Also verify end-to-end greedy from our own encoder output.
			featsFlat := readZipF32(t, &encZip.Reader, tc.Name+".feats.f32")
			feats := reshape2D(featsFlat, cfg.NumMelBins, cfg.MaxSourcePositions*2)
			ownEnc, err := m.Encode(feats)
			if err != nil {
				t.Fatalf("Encode(%s): %v", tc.Name, err)
			}
			gotE2EGreedy, err := m.GreedyContinue([]int{meta.Start}, ownEnc, len(wantGreedy))
			if err != nil {
				t.Fatalf("e2e GreedyContinue(%s): %v", tc.Name, err)
			}
			if !slices.Equal(gotE2EGreedy, wantGreedy) {
				t.Errorf("e2e greedy = %v, want %v", gotE2EGreedy, wantGreedy)
			}
		})
	}
}
