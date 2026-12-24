package mockworker

import (
	"encoding/json"
	"fmt"
	"os"
	"time"
)

type Calibration struct {
	PrefillMsPerUncachedToken float64 `json:"prefill_ms_per_uncached_token"`
	DecodeMsBase              float64 `json:"decode_ms_base"`
	DecodeMsPerRunningSeq     float64 `json:"decode_ms_per_running_seq"`
}

func LoadCalibration(path string) (Calibration, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return Calibration{}, err
	}
	var cal Calibration
	if err := json.Unmarshal(raw, &cal); err != nil {
		return Calibration{}, fmt.Errorf("calibration %s: %w", path, err)
	}
	if cal.PrefillMsPerUncachedToken < 0 || cal.DecodeMsBase < 0 || cal.DecodeMsPerRunningSeq < 0 {
		return Calibration{}, fmt.Errorf("calibration %s: latency parameters must be >= 0", path)
	}
	return cal, nil
}

func ApplyCalibration(cfg Config, cal Calibration) Config {
	cfg.PrefillPerUncachedToken = ms(cal.PrefillMsPerUncachedToken)
	cfg.DecodeBase = ms(cal.DecodeMsBase)
	cfg.DecodePerRunningSeq = ms(cal.DecodeMsPerRunningSeq)
	return cfg
}

func ms(v float64) time.Duration {
	return time.Duration(v * float64(time.Millisecond))
}
