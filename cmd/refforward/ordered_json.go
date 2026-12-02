package main

import (
	"bytes"
	"encoding/json"
	"fmt"
	"io"
)

// jsonField is a single key/raw-value pair in an ordered JSON object.
type jsonField struct {
	Key string
	Raw json.RawMessage
}

// orderedObject is a JSON object whose keys preserve their exact order during
// unmarshaling and marshaling (unlike map[string]any, which encoding/json sorts).
type orderedObject []jsonField

// UnmarshalJSON decodes a JSON object into o in wire order, rejecting non-objects,
// duplicate keys, and trailing data.
func (o *orderedObject) UnmarshalJSON(data []byte) error {
	dec := json.NewDecoder(bytes.NewReader(data))
	tok, err := dec.Token()
	if err != nil {
		return err
	}
	delim, ok := tok.(json.Delim)
	if !ok || delim != '{' {
		return fmt.Errorf("expected JSON object, got %v", tok)
	}
	seen := make(map[string]bool)
	var fields orderedObject
	for dec.More() {
		ktok, err := dec.Token()
		if err != nil {
			return err
		}
		key, ok := ktok.(string)
		if !ok {
			return fmt.Errorf("expected string object key, got %T", ktok)
		}
		if seen[key] {
			return fmt.Errorf("duplicate JSON key %q", key)
		}
		seen[key] = true
		var raw json.RawMessage
		if err := dec.Decode(&raw); err != nil {
			return fmt.Errorf("key %q: %w", key, err)
		}
		fields = append(fields, jsonField{Key: key, Raw: raw})
	}
	endTok, err := dec.Token()
	if err != nil {
		return err
	}
	if endDelim, ok := endTok.(json.Delim); !ok || endDelim != '}' {
		return fmt.Errorf("expected closing '}', got %v", endTok)
	}
	if err := dec.Decode(&struct{}{}); err != io.EOF {
		return fmt.Errorf("unexpected trailing JSON token")
	}
	*o = fields
	return nil
}

// MarshalJSON encodes o as a JSON object preserving field order.
func (o orderedObject) MarshalJSON() ([]byte, error) {
	var buf bytes.Buffer
	buf.WriteByte('{')
	for i, f := range o {
		if i > 0 {
			buf.WriteByte(',')
		}
		kb, err := json.Marshal(f.Key)
		if err != nil {
			return nil, err
		}
		buf.Write(kb)
		buf.WriteByte(':')
		if len(f.Raw) == 0 {
			buf.WriteString("null")
		} else {
			buf.Write(f.Raw)
		}
	}
	buf.WriteByte('}')
	return buf.Bytes(), nil
}

// get returns the raw value of key, if present.
func (o orderedObject) get(key string) (json.RawMessage, bool) {
	for _, f := range o {
		if f.Key == key {
			return f.Raw, true
		}
	}
	return nil, false
}

// has reports whether key is present in o.
func (o orderedObject) has(key string) bool {
	_, ok := o.get(key)
	return ok
}

// keys returns the keys of o in order.
func (o orderedObject) keys() []string {
	ks := make([]string, len(o))
	for i, f := range o {
		ks[i] = f.Key
	}
	return ks
}

// set replaces key in place if present, or appends it to the end.
func (o *orderedObject) set(key string, raw json.RawMessage) {
	for i := range *o {
		if (*o)[i].Key == key {
			(*o)[i].Raw = raw
			return
		}
	}
	*o = append(*o, jsonField{Key: key, Raw: raw})
}
