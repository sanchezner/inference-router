package mockworker

import (
	"errors"
	"time"
)

type Config struct {
	ModelID       string
	BlockSize     int
	BlocksTotal   int
	MaxBatch      int
	QueueCap      int
	CacheBlocks   int
	CharsPerToken int

	PrefillPerUncachedToken time.Duration
	DecodeBase              time.Duration
	DecodePerRunningSeq     time.Duration

	TimeScale  float64
	SlowFactor float64
	Seed       uint64

	DieAfter     int
	ErrorRate    float64
	Hang         bool
	Reject429    bool
	StartupDelay time.Duration
}

func DefaultConfig() Config {
	return Config{
		ModelID:                 "mock",
		BlockSize:               16,
		BlocksTotal:             2048,
		MaxBatch:                32,
		QueueCap:                256,
		CacheBlocks:             2048,
		CharsPerToken:           4,
		PrefillPerUncachedToken: 200 * time.Microsecond,
		DecodeBase:              20 * time.Millisecond,
		DecodePerRunningSeq:     500 * time.Microsecond,
		TimeScale:               1,
		SlowFactor:              1,
		Seed:                    1,
	}
}

func (c Config) Validate() error {
	switch {
	case c.ModelID == "":
		return errors.New("model id must be non-empty")
	case c.BlockSize < 1:
		return errors.New("block size must be >= 1")
	case c.BlocksTotal < 1:
		return errors.New("blocks total must be >= 1")
	case c.MaxBatch < 1:
		return errors.New("max batch must be >= 1")
	case c.QueueCap < 1:
		return errors.New("queue cap must be >= 1")
	case c.CacheBlocks < 0:
		return errors.New("cache blocks must be >= 0")
	case c.CharsPerToken < 1:
		return errors.New("chars per token must be >= 1")
	case c.PrefillPerUncachedToken < 0 || c.DecodeBase < 0 || c.DecodePerRunningSeq < 0:
		return errors.New("latency parameters must be >= 0")
	case !(c.TimeScale > 0):
		return errors.New("time scale must be > 0")
	case !(c.SlowFactor > 0):
		return errors.New("slow factor must be > 0")
	case c.DieAfter < 0:
		return errors.New("die after must be >= 0")
	case !(c.ErrorRate >= 0 && c.ErrorRate <= 1):
		return errors.New("error rate must be in [0, 1]")
	case c.StartupDelay < 0:
		return errors.New("startup delay must be >= 0")
	}
	return nil
}

// simulated duration to clock duration
func (c Config) scale(d time.Duration) time.Duration {
	return time.Duration(float64(d) * c.SlowFactor / c.TimeScale)
}
