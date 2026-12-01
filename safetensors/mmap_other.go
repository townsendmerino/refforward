//go:build !darwin && !linux

package safetensors

import (
	"fmt"
	"os"
)

func mapFile(path string) (data []byte, mapped bool, err error) {
	data, err = os.ReadFile(path)
	if err != nil {
		return nil, false, fmt.Errorf("open %s: %w", path, err)
	}
	return data, false, nil
}

func unmapFile([]byte) error {
	return nil
}
