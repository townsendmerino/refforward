// Checkpoint loading for bidirectional encoders (bert, roberta, xlm-roberta,
// nomic_bert, gte) and their optional classification and MLM/SPLADE heads.

package forward

import (
	"fmt"

	"github.com/townsendmerino/refforward/config"
	"github.com/townsendmerino/refforward/safetensors"
)

// LoadEncoder reads config.json (and optional sentence-transformers modules.json /
// pooling config) and opens safetensors weights from dir. Call Close when done
// to release memory mappings.
func LoadEncoder(dir string) (*Encoder, error) {
	cfg, err := config.LoadEncoderDir(dir)
	if err != nil {
		return nil, err
	}
	store, err := safetensors.OpenDir(dir)
	if err != nil {
		return nil, err
	}
	enc, err := loadEncoderFromStore(cfg, store)
	if err != nil {
		_ = store.Close()
		return nil, err
	}
	return enc, nil
}

// Close releases the underlying safetensors store and any memory mappings.
func (e *Encoder) Close() error {
	if e == nil || e.store == nil {
		return nil
	}
	e.closed = true
	return e.store.Close()
}

// loadEncoderFromStore validates and binds every backbone tensor and any optional
// pooler, sequence-classification, or BERT MLM head present in store.
func loadEncoderFromStore(cfg config.Encoder, store *safetensors.Store) (*Encoder, error) {
	if cfg.ModelType == "embedding_gemma2" {
		return loadEmbeddingGemma2Encoder(cfg, store)
	}
	pfx, err := encoderTensorPrefix(cfg.ModelType, store)
	if err != nil {
		return nil, err
	}

	hSize := cfg.HiddenSize
	interSize := cfg.IntermediateSize

	wordEmb, err := viewTensor(store, pfx+"embeddings.word_embeddings.weight", cfg.VocabSize, hSize)
	if err != nil {
		return nil, err
	}

	var posEmb safetensors.View
	hasPosEmbed := cfg.PosType == config.EncPosAbsolute
	if hasPosEmbed {
		posEmb, err = viewTensor(store, pfx+"embeddings.position_embeddings.weight", cfg.MaxPositionEmbeddings, hSize)
		if err != nil {
			return nil, err
		}
	}

	var typeEmb safetensors.View
	hasTypeEmbed := cfg.TypeVocabSize > 0
	if hasTypeEmbed {
		typeEmb, err = viewTensor(store, pfx+"embeddings.token_type_embeddings.weight", cfg.TypeVocabSize, hSize)
		if err != nil {
			return nil, err
		}
	}

	embLNPrefix := pfx + "embeddings.LayerNorm."
	if cfg.ModelType == "nomic_bert" {
		embLNPrefix = pfx + "emb_ln."
	}
	embedLN, err := readTensor(store, embLNPrefix+"weight", hSize)
	if err != nil {
		return nil, err
	}
	embedLNBias, err := readTensor(store, embLNPrefix+"bias", hSize)
	if err != nil {
		return nil, err
	}

	layers := make([]encoderLayer, cfg.NumHiddenLayers)
	for i := range cfg.NumHiddenLayers {
		switch cfg.ModelType {
		case "nomic_bert":
			lpfx := fmt.Sprintf("%sencoder.layers.%d.", pfx, i)
			if err := loadNomicLayer(cfg, store, lpfx, i, &layers[i]); err != nil {
				return nil, err
			}
		case "gte":
			lpfx := fmt.Sprintf("%sencoder.layer.%d.", pfx, i)
			if err := loadGTELayer(cfg, store, lpfx, &layers[i]); err != nil {
				return nil, err
			}
		default:
			lpfx := fmt.Sprintf("%sencoder.layer.%d.", pfx, i)
			if err := loadEncoderLayer(store, lpfx, hSize, interSize, &layers[i]); err != nil {
				return nil, err
			}
		}
	}

	var invFreq []float64
	if cfg.PosType == config.EncPosRoPE {
		invFreq = ropeInvFreq(cfg.RotaryDim, cfg.RopeTheta)
	}

	enc := &Encoder{
		cfg:                 cfg,
		store:               store,
		wordEmbeddings:      wordEmb,
		hasPosEmbed:         hasPosEmbed,
		positionEmbeddings:  posEmb,
		hasTypeEmbed:        hasTypeEmbed,
		tokenTypeEmbeddings: typeEmb,
		embedLN:             embedLN,
		embedLNBias:         embedLNBias,
		invFreq:             invFreq,
		layers:              layers,
	}

	if store.Has(pfx + "pooler.dense.weight") {
		pv, err := viewTensor(store, pfx+"pooler.dense.weight", hSize, hSize)
		if err != nil {
			return nil, err
		}
		pb, err := readTensor(store, pfx+"pooler.dense.bias", hSize)
		if err != nil {
			return nil, err
		}
		enc.hasPooler = true
		enc.poolerWeight = contigMatrix(pv)
		enc.poolerBias = pb
	}

	if store.Has("classifier.weight") {
		if cfg.ModelType != "bert" {
			return nil, fmt.Errorf("sequence classification head for %q is not implemented (only bert)", cfg.ModelType)
		}
		if !enc.hasPooler {
			return nil, fmt.Errorf("classifier.weight present without %spooler.dense.weight", pfx)
		}
		cw, err := viewTensor(store, "classifier.weight", cfg.NumLabels, hSize)
		if err != nil {
			return nil, err
		}
		cb, err := readTensor(store, "classifier.bias", cfg.NumLabels)
		if err != nil {
			return nil, err
		}
		enc.hasClassifier = true
		enc.classifierWeight = contigMatrix(cw)
		enc.classifierBias = cb
	}

	if store.Has("cls.predictions.transform.dense.weight") {
		if err := loadBertMLMHead(cfg, store, wordEmb, enc); err != nil {
			return nil, err
		}
	}

	return enc, nil
}

// encoderTensorPrefix detects whether backbone weights are stored bare
// ("embeddings.*") or wrapped under a model prefix ("bert.", "roberta.", "gte.").
func encoderTensorPrefix(modelType string, store *safetensors.Store) (string, error) {
	if store.Has("embeddings.word_embeddings.weight") {
		return "", nil
	}
	switch modelType {
	case "bert", "nomic_bert":
		if store.Has("bert.embeddings.word_embeddings.weight") {
			return "bert.", nil
		}
	case "roberta", "xlm-roberta":
		if store.Has("roberta.embeddings.word_embeddings.weight") {
			return "roberta.", nil
		}
	case "gte":
		if store.Has("gte.embeddings.word_embeddings.weight") {
			return "gte.", nil
		}
	}
	return "", fmt.Errorf("missing encoder word_embeddings tensor for model_type %q", modelType)
}

func loadEncoderLayer(store *safetensors.Store, pfx string, hSize, interSize int, l *encoderLayer) error {
	var err error
	var v safetensors.View

	if v, err = viewTensor(store, pfx+"attention.self.query.weight", hSize, hSize); err != nil {
		return err
	}
	l.qWeight = contigMatrix(v)
	if l.qBias, err = readTensor(store, pfx+"attention.self.query.bias", hSize); err != nil {
		return err
	}
	if v, err = viewTensor(store, pfx+"attention.self.key.weight", hSize, hSize); err != nil {
		return err
	}
	l.kWeight = contigMatrix(v)
	if l.kBias, err = readTensor(store, pfx+"attention.self.key.bias", hSize); err != nil {
		return err
	}
	if v, err = viewTensor(store, pfx+"attention.self.value.weight", hSize, hSize); err != nil {
		return err
	}
	l.vWeight = contigMatrix(v)
	if l.vBias, err = readTensor(store, pfx+"attention.self.value.bias", hSize); err != nil {
		return err
	}
	if v, err = viewTensor(store, pfx+"attention.output.dense.weight", hSize, hSize); err != nil {
		return err
	}
	l.oWeight = contigMatrix(v)
	if l.oBias, err = readTensor(store, pfx+"attention.output.dense.bias", hSize); err != nil {
		return err
	}
	if l.attnLN, err = readTensor(store, pfx+"attention.output.LayerNorm.weight", hSize); err != nil {
		return err
	}
	if l.attnLNBias, err = readTensor(store, pfx+"attention.output.LayerNorm.bias", hSize); err != nil {
		return err
	}

	if v, err = viewTensor(store, pfx+"intermediate.dense.weight", interSize, hSize); err != nil {
		return err
	}
	l.interWeight = contigMatrix(v)
	if l.interBias, err = readTensor(store, pfx+"intermediate.dense.bias", interSize); err != nil {
		return err
	}
	if v, err = viewTensor(store, pfx+"output.dense.weight", hSize, interSize); err != nil {
		return err
	}
	l.outWeight = contigMatrix(v)
	if l.outBias, err = readTensor(store, pfx+"output.dense.bias", hSize); err != nil {
		return err
	}
	if l.outLN, err = readTensor(store, pfx+"output.LayerNorm.weight", hSize); err != nil {
		return err
	}
	if l.outLNBias, err = readTensor(store, pfx+"output.LayerNorm.bias", hSize); err != nil {
		return err
	}
	return nil
}

// loadBertMLMHead loads BertOnlyMLMHead (cls.predictions.*).
//
// In safetensors conversions of BertForMaskedLM (including SPLADE), HF omits
// tied parameters cls.predictions.decoder.weight and cls.predictions.decoder.bias
// per BertForMaskedLM._tied_weights_keys:
//   - cls.predictions.decoder.weight is tied to bert.embeddings.word_embeddings.weight
//   - cls.predictions.decoder.bias is tied to cls.predictions.bias
//
// When absent from the safetensors file, we tie them explicitly to those tensors.
func loadBertMLMHead(cfg config.Encoder, store *safetensors.Store, wordEmb safetensors.View, enc *Encoder) error {
	hSize := cfg.HiddenSize
	var err error
	var v safetensors.View

	if v, err = viewTensor(store, "cls.predictions.transform.dense.weight", hSize, hSize); err != nil {
		return err
	}
	enc.mlmTransformWeight = contigMatrix(v)
	if enc.mlmTransformBias, err = readTensor(store, "cls.predictions.transform.dense.bias", hSize); err != nil {
		return err
	}
	if enc.mlmTransformLN, err = readTensor(store, "cls.predictions.transform.LayerNorm.weight", hSize); err != nil {
		return err
	}
	if enc.mlmTransformLNBias, err = readTensor(store, "cls.predictions.transform.LayerNorm.bias", hSize); err != nil {
		return err
	}

	if store.Has("cls.predictions.decoder.weight") {
		if v, err = viewTensor(store, "cls.predictions.decoder.weight", cfg.VocabSize, hSize); err != nil {
			return err
		}
		enc.mlmDecoderWeight = contigMatrix(v)
	} else {
		// Explicitly tie cls.predictions.decoder.weight to word_embeddings.weight.
		enc.mlmDecoderWeight = contigMatrix(wordEmb)
	}

	if store.Has("cls.predictions.decoder.bias") {
		if enc.mlmDecoderBias, err = readTensor(store, "cls.predictions.decoder.bias", cfg.VocabSize); err != nil {
			return err
		}
	} else {
		// Explicitly tie cls.predictions.decoder.bias to cls.predictions.bias.
		if enc.mlmDecoderBias, err = readTensor(store, "cls.predictions.bias", cfg.VocabSize); err != nil {
			return err
		}
	}

	enc.hasMLMHead = true
	return nil
}
