package mockworker

import (
	"os"
	"path/filepath"
	"testing"
	"time"
)

func TestLoadCalibration(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "fit.json")
	body := `{
		"prefill_ms_per_uncached_token": 1.25,
		"decode_ms_base": 2.5,
		"decode_ms_per_running_seq": 0.2
	}`
	if err := os.WriteFile(path, []byte(body), 0o644); err != nil {
		t.Fatal(err)
	}
	cal, err := LoadCalibration(path)
	if err != nil {
		t.Fatal(err)
	}
	cfg := ApplyCalibration(DefaultConfig(), cal)
	if cfg.PrefillPerUncachedToken != 1250*time.Microsecond {
		t.Fatalf("prefill %s", cfg.PrefillPerUncachedToken)
	}
	if cfg.DecodeBase != 2500*time.Microsecond {
		t.Fatalf("decode base %s", cfg.DecodeBase)
	}
	if cfg.DecodePerRunningSeq != 200*time.Microsecond {
		t.Fatalf("decode per seq %s", cfg.DecodePerRunningSeq)
	}
}

func TestLoadCalibrationRejectsNegative(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "fit.json")
	if err := os.WriteFile(path, []byte(`{"prefill_ms_per_uncached_token": -1, "decode_ms_base": 1, "decode_ms_per_running_seq": 1}`), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := LoadCalibration(path); err == nil {
		t.Fatal("expected error")
	}
}
