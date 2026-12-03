package audio

import (
	"archive/zip"
	"path/filepath"
	"testing"
)

type qwen3ASRMeta struct {
	Cases []struct {
		Name   string `json:"name"`
		T      int    `json:"T"`
		Valid  int    `json:"valid"`
		Tokens int    `json:"tokens"`
		DModel int    `json:"d_model"`
		OutDim int    `json:"out_dim"`
	} `json:"cases"`
}

func TestAnchorQwen3ASRTiny(t *testing.T) {
	t.Parallel()
	dir := filepath.Join("..", "testdata", "qwen3asr-tiny")
	m, err := LoadQwen3ASRAudio(dir)
	if err != nil {
		t.Fatalf("LoadQwen3ASRAudio: %v", err)
	}
	defer m.Close()

	zr, err := zip.OpenReader(filepath.Join(dir, "golden.zip"))
	if err != nil {
		t.Fatalf("open golden.zip: %v", err)
	}
	defer zr.Close()

	var meta qwen3ASRMeta
	readZipJSON(t, &zr.Reader, "meta.json", &meta)
	cfg := m.Config()

	const (
		minCos  = 0.99999
		maxDiff = 1e-5
	)
	for _, tc := range meta.Cases {
		t.Run(tc.Name, func(t *testing.T) {
			featsFlat := readZipF32(t, &zr.Reader, tc.Name+".feats.f32")
			feats := reshape2D(featsFlat, cfg.NumMelBins, tc.T)
			maskBytes := readZipBytes(t, &zr.Reader, tc.Name+".mask.u8")
			if len(maskBytes) != tc.T {
				t.Fatalf("mask len = %d, want %d", len(maskBytes), tc.T)
			}
			mask := make([]bool, tc.T)
			for i, b := range maskBytes {
				mask[i] = b != 0
			}

			wantTower := readZipF32(t, &zr.Reader, tc.Name+".tower.f32")
			wantOut := readZipF32(t, &zr.Reader, tc.Name+".out.f32")

			gotTower2D, gotOut2D, err := m.EncodeAndProject(feats, mask)
			if err != nil {
				t.Fatalf("EncodeAndProject(%s): %v", tc.Name, err)
			}
			if len(gotTower2D) != tc.Tokens || len(gotOut2D) != tc.Tokens {
				t.Fatalf("tokens = (%d, %d), want %d", len(gotTower2D), len(gotOut2D), tc.Tokens)
			}

			gotTower := flatten2D(gotTower2D)
			gotOut := flatten2D(gotOut2D)

			cosT := cosine(gotTower, wantTower)
			diffT := maxAbsDiff(gotTower, wantTower)
			cosO := cosine(gotOut, wantOut)
			diffO := maxAbsDiff(gotOut, wantOut)
			t.Logf("qwen3asr-tiny %s: tower cos=%.12f max=%.3e | out cos=%.12f max=%.3e",
				tc.Name, cosT, diffT, cosO, diffO)

			if cosT < minCos {
				t.Errorf("tower cosine = %.12f < %.5f (max=%.3e)", cosT, minCos, diffT)
			}
			if diffT > maxDiff {
				t.Errorf("tower max_abs_diff = %.3e > %.0e (cos=%.12f)", diffT, maxDiff, cosT)
			}
			if cosO < minCos {
				t.Errorf("out cosine = %.12f < %.5f (max=%.3e)", cosO, minCos, diffO)
			}
			if diffO > maxDiff {
				t.Errorf("out max_abs_diff = %.3e > %.0e (cos=%.12f)", diffO, maxDiff, cosO)
			}
		})
	}
}
