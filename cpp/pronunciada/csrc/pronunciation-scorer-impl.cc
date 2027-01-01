// pronunciada/csrc/pronunciation-scorer-impl.cc
//
// Copyright (c)  2026  Moglearn

#include "pronunciada/csrc/pronunciation-scorer-impl.h"

#include <algorithm>
#include <cctype>
#include <chrono>  // NOLINT
#include <cmath>
#include <cstdlib>
#include <limits>
#include <iterator>
#include <numeric>
#include <map>
#include <stdexcept>
#include <set>
#include <string>
#include <utility>

#include "pronunciada/csrc/pronunciation-aligner.h"
#include "pronunciada/csrc/pronunciation-delivery.h"
#include "pronunciada/csrc/pronunciation-lattice.h"
#include "pronunciada/csrc/pronunciation-math.h"
#include "pronunciada/csrc/pronunciation-unread.h"

namespace pronunciada {

namespace {

constexpr double kMinAudioS = 0.25;
constexpr float kSilencePeak = 1e-4f;
constexpr double kBig = std::numeric_limits<double>::max();

// pronunciada/audio.py PARTLY, PARTLY_ROOM_S, PARTLY_LIMITS_S
constexpr double kPartly = 0.9, kPartlyRoomS = 0.08;
constexpr double kPartlyLeastS = 1.0, kPartlyMostS = 10.0;
// A word that begins this close to the end of the recording, or ends this
// close to its start, lies in the silence added around it.
constexpr double kOutsideS = 0.03;
// A word that begins this long after the last sound the model hears was not
// said (pronunciada/scorer.py OVER_S).
constexpr double kOverS = 0.11;
constexpr double kOmittedMax = 0.49;  // the highest probability of an omitted word
constexpr double kDecideAt = 0.5;     // pronunciada/scorer.py DECIDE_AT
// pronunciada/mismatch.py MUCH, MUCH_FREE, MUCH_SLOPE
constexpr double kNotSaid = 0.05;  // scorer.py NOT_SAID
constexpr double kMuch = 3.0, kMuchFree = 10.0, kMuchSlope = 2.0;

double NowMs() {
  using Clock = std::chrono::steady_clock;
  return std::chrono::duration<double, std::milli>(
             Clock::now().time_since_epoch())
      .count();
}

// The longest recording that is scored, in seconds: 120, as in the Python
// package (pronunciada/scorer.py MAX_AUDIO_S); 60 in WebAssembly, whose memory
// ends before two minutes do. PRONUNCIADA_MAX_AUDIO_S sets
// another limit; 0 = none.
double MaxAudioS() {
#ifdef __EMSCRIPTEN__
  const double kDefault = 60.0;
#else
  const double kDefault = 120.0;
#endif
  const char *v = std::getenv("PRONUNCIADA_MAX_AUDIO_S");
  if (!v || !*v) return kDefault;
  double x = 0.0;
  if (!ParseDouble(v, &x) || x != x) return kDefault;
  return std::max(0.0, x);
}

// False, with the Python package's message, for a recording over the limit.
bool CheckDuration(double dur, std::string *error) {
  double lim = MaxAudioS();
  if (dur != dur || dur < 0) {
    *error = "the duration of the audio is not a number of seconds";
    return false;
  }
  if (lim > 0 && dur > lim) {
    *error = "audio is " + FormatDouble("%g", std::nearbyint(dur * 10) / 10) + " s long; the limit is " +
             FormatDouble("%g", lim) +
             " s (memory grows quickly with length). Score it in sentences"
#ifndef __EMSCRIPTEN__
             ", or set PRONUNCIADA_MAX_AUDIO_S"
#endif
        ;
    return false;
  }
  return true;
}

// Samples far outside [-1, 1] are 16- or 32-bit PCM that was made float without
// dividing, or simply too large; clipping them would leave a square wave. The
// divisor is the one of the Python package (pronunciada/audio.py).
float IntegerScale(const std::vector<float> &x) {
  float peak = 0.0f;
  for (float v : x) peak = std::max(peak, std::fabs(v));
  if (peak <= 4.0f) return 1.0f;
  bool whole = true;  // all of them: a recording may begin with zeros
  for (size_t i = 0; i != x.size() && whole; ++i) {
    whole = x[i] == std::nearbyint(x[i]);
  }
  if (whole && peak <= 32768.0f) return 32768.0f;
  if (whole && peak <= 2147483648.0f) return 2147483648.0f;
  return peak;
}

double Round3(double x) { return std::round(x * 1000.0) / 1000.0; }

// Start time of output frame j
double FrameToTime(int32_t j) {
  return j * AcousticModel::kFrameShift + AcousticModel::kTimeOffset;
}

// The audio check's signal-to-noise estimate (pronunciada/quality.py
// measure): 95th minus 10th percentile of the level of 20 ms frames, in dB,
// rounded to four decimals. NaN for an empty or digitally silent recording.
double SnrDb(const float *wav, int32_t n) {
  const int32_t kFrame = 320;
  int32_t frames = n / kFrame;
  if (frames == 0) return kNaN;
  std::vector<double> db(frames), x(kFrame);
  for (int32_t i = 0; i != frames; ++i) {
    for (int32_t k = 0; k != kFrame; ++k) x[k] = wav[i * kFrame + k];
    double mean = SumPairwise(x) / kFrame;
    for (double &v : x) {
      v -= mean;
      v = v * v;
    }
    db[i] = 10.0 * std::log10(SumPairwise(x) / kFrame + 1e-12);
  }
  double p10 = Quantile(db, 0.10), p95 = Quantile(db, 0.95);
  if (p95 < -90) return kNaN;
  return std::round((p95 - p10) * 1e4) / 1e4;
}

// A word whose reference pronunciation is a guess is moved towards
// acceptance by `shift` log-odds (pronunciada/uncertain_word.py)
double ApplyShift(double prob, double shift) {
  if (!(prob > 0.0 && prob < 1.0)) return prob;
  double p = std::min(std::max(prob, 1e-6), 1 - 1e-6);
  return 1.0 / (1.0 + std::exp(-(std::log(p / (1 - p)) + shift)));
}

}  // namespace

std::unique_ptr<PronunciationScorer::Impl> PronunciationScorer::Impl::Create(
    const PronunciationScorerConfig &config, const void *model,
    size_t model_size, const void *bundle, size_t bundle_size) {
  // a bundle that does not match the library (an entry missing or of
  // another type or size) fails here: nothing below is left to throw
  try {
    return CreateOrThrow(config, model, model_size, bundle, bundle_size);
  } catch (const std::exception &e) {
    fprintf(stderr, "pronunciada: cannot create the scorer: %s\n", e.what());
  } catch (...) {
    fprintf(stderr, "pronunciada: cannot create the scorer\n");
  }
  return nullptr;
}

std::unique_ptr<PronunciationScorer::Impl> PronunciationScorer::Impl::CreateOrThrow(
    const PronunciationScorerConfig &config, const void *model,
    size_t model_size, const void *bundle, size_t bundle_size) {
  auto impl = std::make_unique<Impl>();
  std::string error;
  impl->bundle_ = bundle ? Bundle::FromBuffer(bundle, bundle_size, &error)
                         : Bundle::FromFile(config.bundle, &error);
  if (!impl->bundle_) {
    fprintf(stderr, "pronunciada: %s\n", error.c_str());
    return nullptr;
  }
  if (model) {
    impl->model_ =
        AcousticModel::Create(model, model_size, config.num_threads, &error);
  } else if (!config.model.empty()) {
    impl->model_ = AcousticModel::Create(config.model, config.num_threads, &error);
  }
  if (!impl->model_ && (model || !config.model.empty())) {
    fprintf(stderr, "pronunciada: %s\n", error.c_str());
    return nullptr;
  }
  if (!impl->Load(config)) return nullptr;
  return impl;
}

bool PronunciationScorer::Impl::Load(const PronunciationScorerConfig &config) {
  config_ = config;
  const Bundle &b = *bundle_;
  lang_ = b.Text("meta/lang");
  tokens_ = b.Lines("meta/tokens");
  for (size_t i = 0; i != tokens_.size(); ++i) {
    token_id_[tokens_[i]] = static_cast<int32_t>(i);
  }
  if (model_ && model_->Vocab() > 0 &&
      static_cast<size_t>(model_->Vocab()) != tokens_.size()) {
    throw std::runtime_error(
        "the model has " + std::to_string(model_->Vocab()) +
        " output tokens and the bundle has " + std::to_string(tokens_.size()) +
        "; the two files do not belong together");
  }
  pad_.target_s = b.Scalar("meta/edge_target_s");
  pad_.trigger_s = b.Scalar("meta/edge_trigger_s");
  pad_.rel_db = b.Scalar("meta/edge_rel_db");
  pad_.noise_db = b.Scalar("meta/edge_noise_db");
  if (b.Has("meta/edge_room_s")) edge_room_s_ = b.Scalar("meta/edge_room_s");
  bool lead_in = config.lead_in != 0 && b.Has("carrier/count");
  if (lead_in && b.Has("carrier/opt_in") && b.Int("carrier/opt_in")) {
    lead_in = config.lead_in > 0;
  }
  if (lead_in) {
    int32_t nc = b.Int("carrier/count");
    for (int32_t k = 0; k != nc; ++k) {
      carriers_.recordings.push_back(b.Floats("carrier/" + std::to_string(k)));
    }
    if (nc) {
      carriers_.max_speech_s = b.Scalar("carrier/max_speech_s");
      carriers_.gap_s = b.Scalar("carrier/gap_s");
    }
  }
  has_adapter_ = adapter_.Load(b);
  classes_.Load(b);
  has_native_ = native_.Load(b);
  dist_ = b.Floats("dist");
  universal_.Load(b, "universal");
  has_sound_ = b.Has("model/sound/num");
  if (has_sound_) sound_.Load(b, "sound");
  word_.Load(b, "word");
  word_reg_.Load(b, "word_reg");
  sentence_.Load(b, "sentence");
  universal_bias_ = b.Scalar("meta/universal_bias");
  sound_bias_ = b.Scalar("meta/sound_bias");
  int32_t n_caps = b.Int("caps/count");
  if (n_caps) cap_features_ = b.Lines("caps/features");
  for (int32_t k = 0; k != n_caps; ++k) {
    std::string p = "caps/" + std::to_string(k) + "/";
    ContrastCap cap;
    for (const std::string &m : b.Lines(p + "members")) cap.members.insert(m);
    for (const std::string &line : b.Lines(p + "gate")) {
      std::vector<std::string> kv = SplitString(line, '\t');
      auto &set = cap.gate[kv[0]];
      if (kv.size() > 1) {
        for (const std::string &tok : SplitString(kv[1], ' ')) set.insert(tok);
      }
    }
    cap.coef = b.Doubles(p + "coef");
    cap.b = b.Scalar(p + "b");
    cap.offset = b.Scalar(p + "offset");
    caps_.push_back(std::move(cap));
  }
  omission_coef_ = b.Doubles("omission/coef");
  omission_clip_ = b.Scalar("omission/clip");
  uncertain_shift_ = b.Scalar("meta/uncertain_shift");
  has_uncertain_shift_ = uncertain_shift_ == uncertain_shift_;
  if (b.Has("meta/mismatch")) mismatch_ = b.Doubles("meta/mismatch");
  // ---- tones and word stress
  std::string error;
  if (config.prosody) {
    prosody_ = ProsodyScorer::Create(b, config.num_threads, &error);
  }
  if (!prosody_ && !error.empty()) {
    fprintf(stderr, "pronunciada: %s\n", error.c_str());
    return false;
  }
  if (b.Has("pitch/resample_taps")) {
    pitch_taps_ = b.Doubles("pitch/resample_taps");
    pitch_skip_ = b.Int("pitch/resample_skip");
  }
  if (prosody_ && (model_ || config.external_model)) {
    layers_ = prosody_->LayerOutputs();
    for (const std::string &name : layers_) {
      if (model_ && !model_->HasOutput(name)) {
        fprintf(stderr,
                "pronunciada: the model file does not declare the internal "
                "layer '%s' that the tone and stress models read; they run on "
                "pitch alone. Use the file written by "
                "scripts/export_model.py.\n",
                name.c_str());
        layers_.clear();
        break;
      }
    }
  }
  if (b.Has("prosody_word/coef")) {
    prosody_word_coef_ = b.Doubles("prosody_word/coef");
    prosody_word_c_len_ = b.Scalar("prosody_word/c_len");
    prosody_word_c_str_ = b.Scalar("prosody_word/c_str");
  }
  // ---- human-scale scores
  if (b.Has("layers/keys")) {
    std::vector<std::string> keys = b.Lines("layers/keys");
    std::vector<std::string> outs = b.Lines("layers/outputs");
    if (outs.size() != keys.size()) {
      throw std::runtime_error("bundle entries 'layers/keys' and 'layers/outputs' differ in length");
    }
    for (size_t k = 0; k != keys.size(); ++k) layer_output_[keys[k]] = outs[k];
  }
  // ---- per-sound heads: they read encoder stacks 1, 3 and 5
  heads_.Load(b);
  has_identity_ = identity_.Load(b);
  has_lang_id_ = lang_id_.Load(b, lang_);
  insertion_ = lang_ == "ko" || (lang_ == "ja" && b.Has("word_step/c0"));
  word_alternatives_ = b.Has("meta/word_alternatives") && b.Int("meta/word_alternatives") != 0;
  has_length_ = length_.Load(b, tokens_);
  if (b.Has("word_step/c0")) {
    for (const char *k : {"c0", "a_id", "k_id", "a_len", "k_len", "a_mm", "cap", "a_long",
                          "k_long", "a_ins", "k_ins"}) {
      step_[k] = b.Scalar(std::string("word_step/") + k);
    }
    std::vector<std::string> ok = b.Lines("word_step/offset_keys");
    std::vector<double> ov = b.Doubles("word_step/offsets");
    if (ov.size() != ok.size()) {
      throw std::runtime_error("bundle entries 'word_step/offset_keys' and 'word_step/offsets' differ in length");
    }
    for (size_t q = 0; q != ok.size(); ++q) step_offsets_[ok[q]] = ov[q];
    step_offset_global_ = b.Scalar("word_step/offset_global");
  }
  if (b.Has("word_lone/features")) {
    lone_features_ = b.Lines("word_lone/features");
    lone_mu_ = b.Doubles("word_lone/mu");
    lone_sd_ = b.Doubles("word_lone/sd");
    lone_len_ = b.Doubles("word_lone/len");
    lone_str_ = b.Doubles("word_lone/str");
    lone_len_b_ = b.Scalar("word_lone/len_b");
    lone_str_b_ = b.Scalar("word_lone/str_b");
    lone_clip_ = b.Scalar("word_lone/clip");
  }
  if (b.Has("sound_lone/features")) {
    slone_features_ = b.Lines("sound_lone/features");
    slone_mu_ = b.Doubles("sound_lone/mu");
    slone_sd_ = b.Doubles("sound_lone/sd");
    slone_len_ = b.Doubles("sound_lone/len");
    slone_str_ = b.Doubles("sound_lone/str");
    slone_len_b_ = b.Scalar("sound_lone/len_b");
    slone_str_b_ = b.Scalar("sound_lone/str_b");
    slone_clip_ = b.Scalar("sound_lone/clip");
    slone_shift_ = b.Scalar("sound_lone/shift");
  }
  if (b.Has("word_lang/features")) {
    wl_features_ = b.Lines("word_lang/features");
    wl_coef_ = b.Doubles("word_lang/coef");
    wl_b0_ = b.Scalar("word_lang/b0");
    wl_clip_ = b.Scalar("word_lang/clip");
    wl_oov_shift_ = b.Scalar("word_lang/oov_shift");
  }
  if ((!heads_.Empty() || has_identity_ || has_lang_id_) && (model_ || config.external_model)) {
    for (const char *k : {"enc1", "enc3", "enc5"}) {
      const std::string &name = layer_output_.at(k);
      if (model_ && !model_->HasOutput(name)) {
        fprintf(stderr,
                "pronunciada: the model file does not declare the internal layer "
                "'%s'; the contrast and identity heads are skipped. Use the "
                "file written by scripts/export_model.py.\n",
                name.c_str());
        heads_ = ContrastHeads();
        has_identity_ = false;
        has_lang_id_ = false;
        break;
      }
      if (std::find(layers_.begin(), layers_.end(), name) == layers_.end()) {
        layers_.push_back(name);
      }
    }
  }
  delivery_ = config.delivery && b.Has("layers/keys");
  if (delivery_) {
    has_word_score_ = b.Has("model/word_score/num");
    if (has_word_score_) {
      word_score_.Load(b, "word_score");
      word_score_proj_ = LoadProjection(b, "word_score_proj/");
    }
    has_sound_score_ = b.Has("model/sound_score/num");
    if (has_sound_score_) {
      sound_score_.Load(b, "sound_score");
      sound_score_blend_ = b.Scalar("sound_score/blend");
      ctx_mu_ = b.Floats("sound_ctx/mu");
      ctx_sd_ = b.Floats("sound_ctx/sd");
      ctx_w_ = b.Floats("sound_ctx/W");
      ctx_b_ = b.Floats("sound_ctx/b");
      proto_mu_ = b.Floats("sound_proto/mu");
      proto_sd_ = b.Floats("sound_proto/sd");
      proto_p_ = b.Floats("sound_proto/P");
      std::vector<std::string> ph = b.Lines("sound_proto/phones");
      for (size_t i = 0; i != ph.size(); ++i) proto_index_[ph[i]] = i;
      has_sound_rank_ = b.Has("model/sound_rank/num");
      if (has_sound_rank_) {
        sound_rank_.Load(b, "sound_rank");
        sound_rank_weight_ = b.Scalar("sound_rank/weight");
      }
    }
    sentence_proj_ = LoadProjection(b, "sentence_proj/");
    for (const std::string &c : sentence_.NumColumns()) {
      sentence_reads_delivery_ = sentence_reads_delivery_ || c == "v_int_mean";
    }
    seq_ = SentenceHead::Create(b, &error);
    if (!seq_ && !error.empty()) {
      fprintf(stderr, "pronunciada: %s\n", error.c_str());
      return false;
    }
    if (seq_) {
      seq_weight_ = b.Scalar("seq/weight");
      seq_sound_weight_ = b.Scalar("seq/sound_weight");
      seq_word_weight_ = b.Scalar("seq/word_weight");
    }
    if (b.Has("nativeness/layers")) {
      nat_layers_ = b.Lines("nativeness/layers");
      nat_mu_ = b.Doubles("nativeness/mu");
      nat_sd_ = b.Doubles("nativeness/sd");
      nat_w_ = b.Doubles("nativeness/W");
      nat_b_ = b.Scalar("nativeness/b");
      nat_ref_ = b.Doubles("nativeness/reference");
      nat_calib_ = b.Doubles("nativeness/calibration");
      if (b.Has("nativeness/penalty")) nat_penalty_ = b.Doubles("nativeness/penalty");
    }
    if (b.Has("learner/layers")) {
      lrn_layers_ = b.Lines("learner/layers");
      lrn_mu_ = b.Doubles("learner/mu");
      lrn_sd_ = b.Doubles("learner/sd");
      lrn_w_ = b.Doubles("learner/W");
      lrn_b_ = b.Scalar("learner/b");
      lrn_ref_ = b.Doubles("learner/reference");
      lrn_step_ = b.Doubles("learner/step");
    }
    if (b.Has("sentence_recal/scores")) {
      for (const std::string &k : b.Lines("sentence_recal/scores")) {
        recal_[k] = b.Doubles("sentence_recal/" + k);
      }
    }
    // every layer these read, plus the prosody model's
    std::vector<std::string> need;
    auto add_key = [&](const std::string &key) {
      std::string k = key.substr(0, key.find('.'));
      const std::string &name = layer_output_.at(k);
      if (std::find(need.begin(), need.end(), name) == need.end()) need.push_back(name);
    };
    for (const std::string &k : word_score_proj_.layers) add_key(k);
    for (const std::string &k : sentence_proj_.layers) add_key(k);
    for (const std::string &k : nat_layers_) add_key(k);
    for (const std::string &k : lrn_layers_) add_key(k);
    if (seq_) {
      for (const std::string &k : seq_->Layers()) add_key(k);
    }
    if (has_sound_score_) {
      for (const char *k : {"enc1", "enc3", "enc5"}) add_key(k);
    }
    for (const std::string &name : need) {
      if (model_ && !model_->HasOutput(name)) {
        fprintf(stderr,
                "pronunciada: the model file does not declare the internal "
                "layer '%s'; the human-scale scores are skipped. Use the "
                "file written by scripts/export_model.py.\n",
                name.c_str());
        delivery_ = false;
        break;
      }
      if (std::find(layers_.begin(), layers_.end(), name) == layers_.end()) {
        layers_.push_back(name);
      }
    }
  }
  // ---- the second network
  const char *no_judge = std::getenv("PRONUNCIADA_JUDGE");
  if (delivery_ && !(no_judge && std::string(no_judge) == "0")) {
    judge_ = Judge::Create(b, config.num_threads, &error);
    if (!judge_ && !error.empty()) {
      fprintf(stderr, "pronunciada: %s\n", error.c_str());
      return false;
    }
  }
  if (judge_) {
    for (const std::string &name : judge_->LayerOutputs()) {
      if (model_ && !model_->HasOutput(name)) {
        fprintf(stderr,
                "pronunciada: the model file does not declare the internal "
                "layer '%s'; the second network is skipped. Use the file "
                "written by scripts/export_model.py.\n",
                name.c_str());
        judge_.reset();
        break;
      }
      if (std::find(layers_.begin(), layers_.end(), name) == layers_.end()) {
        layers_.push_back(name);
      }
    }
  }
  if (b.Has("stress_rel/coef")) {
    rel_mu_ = b.Doubles("stress_rel/rel_mu");
    rel_sd_ = b.Doubles("stress_rel/rel_sd");
    rel_median_ = b.Doubles("stress_rel/rel_median");
    rel_coef_ = b.Doubles("stress_rel/coef");
    rel_b0_ = b.Scalar("stress_rel/b0");
    rel_shift_ = b.Scalar("stress_rel/shift");
  }
  if (b.Has("contrast_word/knee")) {
    contrast_knee_ = b.Doubles("contrast_word/knee");
    contrast_width_ = b.Scalar("contrast_word/width");
    contrast_floor_ = b.Scalar("contrast_word/floor");
  }
  has_char_ = prosody_ && prosody_->IsTone() && b.Has("model/char/num");
  if (has_char_) char_.Load(b, "char");
  if (config.debug) {
    fprintf(stderr,
            "pronunciada: language %s, %zu tokens, adapter %s, %d cap(s), "
            "%s %s\n",
            lang_.c_str(), tokens_.size(), has_adapter_ ? "yes" : "no", n_caps,
            prosody_ && !prosody_->IsTone() ? "stress" : "tones",
            prosody_ ? (layers_.empty() ? "pitch only" : "yes") : "no");
  }
  return true;
}

PronunciationScorer::Impl::Projection PronunciationScorer::Impl::LoadProjection(
    const Bundle &b, const std::string &prefix) {
  Projection p;
  if (!b.Has(prefix + "W")) return p;
  p.layers = b.Lines(prefix + "layers");
  p.names = b.Lines(prefix + "names");
  p.mu = b.Doubles(prefix + "mu");
  p.sd = b.Doubles(prefix + "sd");
  p.w = b.Doubles(prefix + "W");
  p.b = b.Doubles(prefix + "b");
  return p;
}

// Word-level contrast factor (pronunciada/contrast_word.py): 1 while the
// lowest contrast log-odds of the word's judged sounds is above a knee placed
// at a low native quantile, then falling to `floor` over `width`.
bool PronunciationScorer::Impl::ContrastWordFactor(const std::vector<double> &cap,
                                                   int32_t a, int32_t b,
                                                   double s,
                                                   double *factor) const {
  if (contrast_knee_.empty()) return false;
  double lo = kInf;
  for (int32_t i = a; i != b; ++i) {
    if (IsFinite(cap[i])) lo = std::min(lo, cap[i]);
  }
  if (lo == kInf) return false;
  const std::vector<double> &k = contrast_knee_;
  s = std::min(std::max(s, 0.0), 1.0);
  double knee = s <= 0.5 ? k[0] + (k[1] - k[0]) * 2 * s
                         : k[1] + (k[2] - k[1]) * (2 * s - 1);
  double t = std::min(std::max((knee - lo) / contrast_width_, 0.0), 1.0);
  *factor = 1.0 - (1.0 - contrast_floor_) * t;
  return true;
}

// P(the word's tones, or its stress, are right) from the lowest and
// second-lowest log-odds over its scored syllables (pronunciada/scorer.py
// _pros_prob)
double PronunciationScorer::Impl::ProsodyWordFactor(
    const std::vector<double> &probs, double s) const {
  std::vector<double> q;
  for (double p : probs) q.push_back(Logit(p));
  std::sort(q.begin(), q.end());
  const std::vector<double> &c = prosody_word_coef_;
  double z = c[0] + c[1] * q[0] + c[2] * (q.size() > 1 ? q[1] : q[0]) +
             c[3] * static_cast<double>(q.size());
  double zl = z + prosody_word_c_len_, zs = z + prosody_word_c_str_;
  return Sigmoid(BlendLogit(zl, std::min(zs, zl), s));
}

// pronunciada/stress_rel.py factor(): a logistic regression of the stress
// evidence with its interactions with the reliability of the pitch and
// energy evidence for the word, moved towards acceptance by a fixed shift.
// reliability: voiced share, mean voicing probability and mean energy over
// the word, log number of syllables, clip SNR, speaking rate (NaN = unknown).
double PronunciationScorer::Impl::StressReliabilityFactor(
    const std::vector<double> &probs, const std::vector<double> &reliability,
    double s) const {
  std::vector<double> q;
  for (double p : probs) {
    double c = Clip(p, 1e-6, 1 - 1e-6);
    q.push_back(std::log(c / (1 - c)));
  }
  std::sort(q.begin(), q.end());
  double f[3] = {q[0], q.size() > 1 ? q[1] : q[0], static_cast<double>(q.size())};
  size_t nr = rel_mu_.size();
  std::vector<double> x(f, f + 3), rz(nr);
  for (size_t k = 0; k != nr; ++k) {
    double v = IsFinite(reliability[k]) ? reliability[k] : rel_median_[k];
    rz[k] = (v - rel_mu_[k]) / rel_sd_[k];
  }
  for (size_t k = 0; k != nr; ++k) x.push_back(f[0] * rz[k]);
  for (size_t k = 0; k != nr; ++k) x.push_back(rz[k]);
  double z = 0.0;
  for (size_t k = 0; k != x.size(); ++k) z += x[k] * rel_coef_[k];
  z += rel_b0_;
  // strictness: the shipped channel's own spread around s = 0.5
  const std::vector<double> &c = prosody_word_coef_;
  double z0 = c[0] + c[1] * f[0] + c[2] * f[1] + c[3] * f[2];
  double zl = z0 + prosody_word_c_len_;
  double zs = std::min(z0 + prosody_word_c_str_, zl);
  s = std::min(std::max(s, 0.0), 1.0);
  z += ((1 - s) * zl + s * zs) - (0.5 * zl + 0.5 * zs);
  return 1.0 / (1.0 + std::exp(-(z + rel_shift_)));
}

bool PronunciationScorer::Impl::CheckTarget(const Target &target,
                                            std::string *error) const {
  if (!target.lang.empty() && target.lang != lang_) {
    *error = "target is for '" + target.lang + "', the bundle is for '" +
             lang_ + "'";
    return false;
  }
  if (target.sounds.empty()) {
    *error = "no scorable sounds in the target";
    return false;
  }
  if (static_cast<int32_t>(target.sounds.size()) > kMaxTargetSounds) {
    *error = TooManySounds();
    return false;
  }
  for (const TargetSound &p : target.sounds) {
    std::vector<std::string> cps = SplitUtf8(p.ipa);
    if (cps.empty() || classes_.IsModifier(cps[0])) {
      *error = "'" + p.ipa + "' is not a sound (docs/PHONES.md)";
      return false;
    }
  }
  for (const TargetWord &w : target.words) {
    for (const WordReading &rd : w.alternatives) {
      std::vector<Slot> slots;
      if (!SlotsFromSounds(rd.sounds, token_id_, &slots, error)) return false;
    }
  }
  return true;
}

// Per sound, the capped log-odds of the contrast caps that fire (NaN where
// none does): a small logistic on the raw evidence of one sound.
std::vector<double> PronunciationScorer::Impl::CapLogits(const Table &tab) const {
  int32_t n = tab.rows;
  std::vector<double> out(n, kNaN);
  if (caps_.empty() || n == 0) return out;
  const std::vector<std::string> &phone = tab.text.at("phone");
  const std::vector<std::string> &comp = tab.text.at("comp_tok");
  std::vector<const std::vector<double> *> cols;
  for (const std::string &f : cap_features_) cols.push_back(&tab.num.at(f));
  for (const ContrastCap &c : caps_) {
    for (int32_t i = 0; i != n; ++i) {
      if (!c.members.count(phone[i]) || comp[i].empty()) continue;
      auto g = c.gate.find(phone[i]);
      if (g == c.gate.end()) g = c.gate.find("*");
      if (g == c.gate.end() || !g->second.count(comp[i])) continue;
      double z = 0.0;
      for (size_t k = 0; k != cols.size(); ++k) {
        double v = (*cols[k])[i];
        // nan -> 0, +inf -> 30, -inf -> -30, then clipped to [-30, 30]
        v = v != v ? 0.0 : std::min(std::max(v, -30.0), 30.0);
        z += v * c.coef[k];
      }
      z = z + c.b + c.offset;
      out[i] = out[i] == out[i] ? std::min(out[i], z) : z;
    }
  }
  return out;
}

// P(the word was said): logistic on the largest and mean llr_del of its
// sounds (pronunciada/scorer.py _present_prob)
double PronunciationScorer::Impl::PresentProb(const std::vector<double> &llr_del,
                                              int32_t a, int32_t b) const {
  std::vector<double> d;
  for (int32_t i = a; i != b; ++i) {
    double v = llr_del[i];
    if (v != v) {
      v = 0.0;
    } else if (v == kInf) {
      v = kBig;
    } else if (v == kNegInf) {
      v = -kBig;
    }
    d.push_back(Clip(v, -omission_clip_, omission_clip_));
  }
  double mx = *std::max_element(d.begin(), d.end());
  double mean = SumPairwise(d) / d.size();
  const std::vector<double> &c = omission_coef_;
  double z = c[0] + c[1] * mx + c[2] * mean + c[3] * (d.size() == 1 ? 1.0 : 0.0) +
             c[4] * (d.size() == 2 ? 1.0 : 0.0);
  return Sigmoid(z);
}

// Mandarin: one score per character (pronunciada/char_score.py). Trees on
// the syllable's tone evidence, its sounds' evidence and its word's sound
// evidence, read at strictness 0.5 whatever the strictness of the call;
// the score is 1 - P(a teacher marks the character wrong).
void PronunciationScorer::Impl::CharScores(
    const Target &target, const Evidence &ev, const Table &tab,
    const std::vector<double> &s_zl, const std::vector<double> &s_zs,
    const std::vector<double> &wzl, const std::vector<double> &wzs,
    const std::vector<double> &cap, const std::vector<SyllableProsody> &tones,
    PronunciationResult *r) const {
  auto lg = [](double p) {
    return std::log(Clip(p, 1e-6, 1 - 1e-6) / Clip(1 - p, 1e-6, 1.0));
  };
  // np.min / np.mean of a possibly empty selection
  auto mn = [](const std::vector<double> &x) {
    if (x.empty()) return kNaN;
    double m = kInf;
    for (double v : x) {
      if (v != v) return kNaN;
      m = std::min(m, v);
    }
    return m;
  };
  auto me = [](const std::vector<double> &x) {
    return x.empty() ? kNaN : SumPairwise(x) / x.size();
  };
  int32_t n = static_cast<int32_t>(target.syllables.size());
  int32_t np = static_cast<int32_t>(target.sounds.size());
  std::vector<double> p05(np);
  for (int32_t i = 0; i != np; ++i) {
    p05[i] = Sigmoid(BlendLogit(s_zl[i], s_zs[i], 0.5));
  }
  const std::vector<double> &llr = tab.num.at("llr_sub");
  const std::vector<double> &z = tab.num.at("z_llr_sub");
  const std::vector<double> &pk = tab.num.at("peak_post");
  const std::vector<double> &llr_del = tab.num.at("llr_del");
  auto one_hot = [](int32_t tone, std::vector<double> *row) {
    int32_t t = std::min(std::max(tone, 0), 5);
    for (int32_t k = 0; k != 6; ++k) row->push_back(k == t ? 1.0 : 0.0);
  };
  for (int32_t si = 0; si != n; ++si) {
    const TargetSyllable &sy = target.syllables[si];
    if (sy.tone <= 0 || !tones[si].tone_scored) continue;
    int32_t a = sy.first_sound, b = sy.end_sound;
    std::vector<double> row;
    // tone: its log-odds, the five tone posteriors, the expected tone and
    // the tones around it, length and position
    row.push_back(lg(tones[si].tone_prob));
    for (int k = 0; k != 5; ++k) row.push_back(lg(tones[si].tone_probs[k]));
    one_hot(sy.tone, &row);
    one_hot(si > 0 ? target.syllables[si - 1].tone : 0, &row);
    one_hot(si + 1 < n ? target.syllables[si + 1].tone : 0, &row);
    int32_t frames =
        b > a ? std::max(ev.slots[b - 1].end_frame - ev.slots[a].start_frame, 1)
              : 1;
    row.push_back(std::log1p(static_cast<double>(frames)));
    row.push_back(static_cast<double>(si) / std::max(n - 1, 1));
    row.push_back(si == n - 1 ? 1.0 : 0.0);
    row.push_back(si == 0 ? 1.0 : 0.0);
    // sounds: all of them, the onset, the nucleus and the coda
    std::vector<int32_t> idx, nuc, on, co;
    for (int32_t i = a; i != b; ++i) {
      idx.push_back(i);
      if (target.sounds[i].nucleus) nuc.push_back(i);
    }
    for (int32_t i : idx) {
      if (nuc.empty() || i < nuc.front()) on.push_back(i);
      if (!nuc.empty() && i > nuc.back()) co.push_back(i);
    }
    auto take = [](const std::vector<double> &x, const std::vector<int32_t> &ix) {
      std::vector<double> out;
      for (int32_t i : ix) out.push_back(x[i]);
      return out;
    };
    std::vector<double> lgp;
    for (int32_t i : idx) lgp.push_back(lg(p05[i]));
    row.push_back(lg(mn(take(p05, idx))));
    row.push_back(lg(mn(take(p05, on))));
    row.push_back(lg(mn(take(p05, nuc))));
    row.push_back(lg(mn(take(p05, co))));
    row.push_back(me(lgp));
    row.push_back(mn(take(llr, idx)));
    row.push_back(me(take(llr, idx)));
    row.push_back(mn(take(z, idx)));
    row.push_back(me(take(z, idx)));
    row.push_back(mn(take(pk, idx)));
    row.push_back(me(take(pk, idx)));
    row.push_back(mn(take(llr, on)));
    row.push_back(mn(take(llr, nuc)));
    row.push_back(mn(take(llr, co)));
    row.push_back(mn(take(z, on)));
    row.push_back(mn(take(z, nuc)));
    row.push_back(static_cast<double>(idx.size()));
    row.push_back(on.empty() ? 0.0 : 1.0);
    row.push_back(co.empty() ? 0.0 : 1.0);
    // the word
    const TargetWord &tw = target.words[sy.word];
    double w05 = Sigmoid(BlendLogit(wzl[sy.word],
                                    Minimum(wzs[sy.word], wzl[sy.word]), 0.5));
    double present = PresentProb(llr_del, tw.first_sound, tw.end_sound);
    double con = 1.0;
    ContrastWordFactor(cap, tw.first_sound, tw.end_sound, 0.5, &con);
    row.push_back(lg(w05));
    row.push_back(lg(present));
    row.push_back(lg(con));
    row.push_back(static_cast<double>(tw.end_syllable - tw.first_syllable));
    if (!IsFinite(row[0])) continue;
    r->syllables[si].prob = 1.0 - char_.Predict("err", row);
  }
}

PronunciationScorer::Prepared PronunciationScorer::Impl::Prepare(
    const float *samples, int32_t n, int32_t sample_rate, const Target &target) const {
  Prepared p;
  if (sample_rate != AcousticModel::kSampleRate) {
    p.error = "sample_rate must be 16000 (got " + std::to_string(sample_rate) +
              "); resample before scoring";
    return p;
  }
  if (n < 0 || (n > 0 && !samples)) {
    p.error = "the number of samples is negative, or there are no samples";
    return p;
  }
  if (!CheckDuration(static_cast<double>(n) / AcousticModel::kSampleRate, &p.error)) return p;
  if (!CheckTarget(target, &p.error)) return p;
  p.samples.assign(samples, samples + n);
  for (float &v : p.samples) {
    // not a number: silence; infinite: full scale
    if (!std::isfinite(v)) v = v != v ? 0.0f : v > 0 ? 1.0f : -1.0f;
  }
  float scale = IntegerScale(p.samples);
  for (float &v : p.samples) v = std::min(std::max(v / scale, -1.0f), 1.0f);
  p.num_samples = n;
  if (edge_room_s_ > 0) {
    // A clip cut right at its first or last sound is scored with a little
    // silence there, so that the sounds at the edge have room at every stage;
    // Finish gives times on the clip's own clock (audio.py edge_room).
    EdgePadOptions tight;  // one trigger for every language
    tight.rel_db = pad_.rel_db;
    tight.noise_db = pad_.noise_db;
    int32_t before = 0, after = 0;
    EdgePad(p.samples.data(), n, tight, &before, &after);
    int32_t room = static_cast<int32_t>(std::nearbyint(edge_room_s_ / 0.02)) * 320;
    if (before) {
      p.lead = room;
      p.samples.insert(p.samples.begin(), room, 0.0f);
    }
    if (after) p.samples.insert(p.samples.end(), room, 0.0f);
    n = static_cast<int32_t>(p.samples.size());
  }
  p.plan = AcousticModel::Plan(p.samples.data(), n, pad_,
                               carriers_.recordings.empty() ? nullptr : &carriers_);
  p.outputs = layers_;
  return p;
}

// Every sound of the text takes at least a moment in the alignment, so the
// sounds that are not in the recording would be laid over the ones that are.
bool PronunciationScorer::Impl::MakeRoom(const std::vector<ModelOutput> &outputs,
                                         const Target &target, Prepared *p) const {
  if (!p->error.empty() || p->has_room || target.words.size() < 2 ||
      outputs.size() != p->plan.runs.size()) {
    return false;
  }
  p->has_room = true;
  const AcousticOutput ac = AcousticModel::Combine(p->plan, outputs);
  std::vector<int32_t> sounds;
  int32_t previous = -1;
  for (int32_t t = 0; t < ac.num_frames; ++t) {
    const float *row = ac.log_probs.data() + static_cast<size_t>(t) * ac.vocab;
    int32_t id = static_cast<int32_t>(std::max_element(row, row + ac.vocab) - row);
    if (id != previous && id >= 4) sounds.push_back(id);  // ids 0-3 are not speech
    previous = id;
  }
  std::vector<std::vector<int32_t>> symbols(target.words.size());
  for (const TargetSound &s : target.sounds) {
    for (const std::string &c : SplitUtf8(s.ipa)) {
      auto it = token_id_.find(c);
      symbols[s.word].push_back(it == token_id_.end() ? -1 : it->second);
    }
  }
  std::vector<bool> numbers;
  for (const TargetWord &w : target.words) {
    numbers.push_back(w.text.find_first_of("0123456789") != std::string::npos);
  }
  p->said = SaidWords(sounds, symbols, numbers);
  if (!p->said.empty()) p->part = PartOf(target, p->said);
  size_t wanted = 0;
  int32_t num_words = 0;
  for (size_t k = 0; k != symbols.size(); ++k) {
    if (!p->said.empty() && !p->said[k]) continue;
    wanted += symbols[k].size();
    ++num_words;
  }
  if (num_words < 2) return false;
  const size_t heard = sounds.size();
  if (heard == 0 || heard >= kPartly * wanted) return false;
  double s = std::min(std::max(kPartlyRoomS * (static_cast<double>(wanted) - heard),
                               kPartlyLeastS),
                      kPartlyMostS);
  int32_t room = 320 * static_cast<int32_t>(std::nearbyint(s * AcousticModel::kSampleRate / 320));
  std::vector<float> samples(static_cast<size_t>(p->num_samples) + 2 * static_cast<size_t>(room),
                             0.0f);
  std::copy_n(p->samples.begin() + p->lead, p->num_samples, samples.begin() + room);
  p->samples = std::move(samples);
  p->lead = room;
  p->plan = AcousticModel::Plan(p->samples.data(), static_cast<int32_t>(p->samples.size()), pad_,
                                carriers_.recordings.empty() ? nullptr : &carriers_);
  return true;
}

PronunciationResult PronunciationScorer::Impl::Score(const float *samples,
                                                     int32_t n,
                                                     int32_t sample_rate,
                                                     const Target &target,
                                                     float strictness) const {
  PronunciationResult r;
  if (!model_) {
    r.error = "this scorer was created without a speech model";
    return r;
  }
  Prepared p = Prepare(samples, n, sample_rate, target);
  if (!p.error.empty()) {
    r.error = p.error;
    return r;
  }
  double t0 = NowMs();
  std::vector<ModelOutput> outs;
  for (const ModelRun &run : p.plan.runs) outs.push_back(model_->Forward(run, p.outputs));
  if (MakeRoom(outs, target, &p)) {
    outs.clear();
    for (const ModelRun &run : p.plan.runs) outs.push_back(model_->Forward(run, p.outputs));
  }
  double ms_model = NowMs() - t0;
  Started st = Start(p, outs, target, strictness);
  while (!st.plan.runs.empty()) {
    t0 = NowMs();
    outs.clear();
    for (const ModelRun &run : st.plan.runs) outs.push_back(model_->Forward(run, p.outputs));
    ms_model += NowMs() - t0;
    ListenAgain(p, outs, target, &st);
  }
  r = End(p, std::move(st), target);
  r.ms_model = ms_model;
  return r;
}

PronunciationResult PronunciationScorer::Impl::Finish(const Prepared &p,
                                                      const std::vector<ModelOutput> &outputs,
                                                      const Target &target,
                                                      float strictness) const {
  return End(p, Start(p, outputs, target, strictness), target);  // the first listen only
}

// Whether each word was read; empty when no word was skipped (pronunciada/
// unread.py skipped). The alignment finds a skipped word but lays its sounds
// over its neighbors, and a third of them failed with it. So a word that is
// called missing is taken out when the recording fits the text better without
// it; one at a time, the best first.
std::vector<bool> PronunciationScorer::Impl::Skipped(const AcousticOutput &ac,
                                                     const Target &target) const {
  static const double kGain = 2.0;  // in log-probability
  static const int32_t kMost = 6, kShort = 4;
  static const int32_t kAround = 12;  // sounds on each side that are weighed with a word
  static const double kOthers = 1.0 / 3.0;
  const size_t num_words = target.words.size();
  const int32_t rows = ac.num_frames;
  if (num_words < 3) return {};
  std::vector<bool> on(num_words, true);
  Target now = target;
  // the sounds [lo, a) and [b, hi) of `now` against the rows [t0, t1)
  auto fit = [&](int32_t lo, int32_t a, int32_t b, int32_t hi, int32_t t0, int32_t t1, Evidence *ev) {
    std::vector<TargetSound> sounds(now.sounds.begin() + lo, now.sounds.begin() + a);
    sounds.insert(sounds.end(), now.sounds.begin() + b, now.sounds.begin() + hi);
    std::vector<Slot> slots;
    std::string error;
    if (sounds.empty() || !SlotsFromSounds(sounds, token_id_, &slots, &error)) return false;
    *ev = ScoreSlots(ac.log_probs.data() + static_cast<size_t>(t0) * ac.vocab, t1 - t0, ac.vocab, slots, tokens_);
    return ev->possible;
  };
  Evidence score;
  {
    std::string error;
    const int32_t n = static_cast<int32_t>(now.sounds.size());
    if (!CheckTarget(now, &error) || !fit(0, n, n, n, 0, rows, &score)) return {};
  }
  // the sounds and the rows around the sounds a to b: what is further away fits
  // the same with them and without them
  struct Window {
    int32_t lo, hi, t0, t1;
  };
  auto around = [&](int32_t a, int32_t b) {
    const int32_t n = static_cast<int32_t>(now.sounds.size());
    Window w{std::max(0, a - kAround), std::min(n, b + kAround), 0, rows};
    if (w.lo > 0) w.t0 = score.slots[w.lo].start_frame;
    if (w.hi < n) w.t1 = score.slots[w.hi - 1].end_frame;
    return w;
  };
  // the rows in which the speech model begins to hear a sound
  std::vector<bool> heard(rows, false);
  int32_t previous = -1;
  for (int32_t t = 0; t != rows; ++t) {
    const float *row = ac.log_probs.data() + static_cast<size_t>(t) * ac.vocab;
    int32_t id = static_cast<int32_t>(std::max_element(row, row + ac.vocab) - row);
    heard[t] = id != previous && id >= 4;  // ids 0-3 are not speech
    previous = id;
  }
  for (int32_t round = 0; round != kMost; ++round) {
    std::vector<double> del;
    for (const SlotEvidence &s : score.slots) del.push_back(s.llr_del);
    std::set<int32_t> gone;
    for (size_t k = 0; k != now.words.size(); ++k) {
      if (PresentProb(del, now.words[k].first_sound, now.words[k].end_sound) < 0.5) gone.insert(static_cast<int32_t>(k));
    }
    // half of the text missing: another text, or noise
    if (gone.empty() || now.words.size() < 3 || gone.size() * 2 > num_words) break;
    double best = -1;
    std::set<int32_t> out;
    for (int32_t k : gone) {
      const int32_t a = now.words[k].first_sound, b = now.words[k].end_sound;
      if (b - a < kShort) continue;  // a short word is often only swallowed
      const Window w = around(a, b);
      if (w.t1 - w.t0 < 4 || w.hi - w.lo == b - a) continue;
      Evidence has, less;
      if (!fit(w.lo, w.hi, w.hi, w.hi, w.t0, w.t1, &has) || !fit(w.lo, a, b, w.hi, w.t0, w.t1, &less)) continue;
      const double gain = less.l_can - has.l_can;
      if (!(gain >= kGain) || gain < best) continue;
      // sounds in its place that are no other word's: another word was said
      // there, and its sounds must not fall to the neighbors
      int32_t from = rows, to = 0, others = 0;
      for (int32_t i = a; i != b; ++i) {
        from = std::min<int32_t>(from, score.slots[i].start_frame);
        to = std::max<int32_t>(to, score.slots[i].end_frame);
      }
      for (int32_t r = std::max(from, 0); r < std::min(to, rows); ++r) others += heard[r];
      for (const SlotEvidence &q : less.slots) others -= q.start_frame + w.t0 >= from && q.start_frame + w.t0 < to;
      if (static_cast<double>(others) / (b - a) >= kOthers) continue;
      best = gain;
      out = {k};
    }
    if (out.empty()) break;
    // a short word beside it that was missing too would now find room and pass
    for (int32_t step : {-1, 1}) {
      int32_t k = (step < 0 ? *out.begin() : *out.rbegin()) + step;
      while (gone.count(k) && now.words[k].end_sound - now.words[k].first_sound < kShort &&
             now.words.size() - out.size() > 2) {
        const int32_t a = now.words[*out.begin()].first_sound, b = now.words[*out.rbegin()].end_sound;
        const int32_t c = std::min<int32_t>(a, now.words[k].first_sound), d = std::max<int32_t>(b, now.words[k].end_sound);
        const Window w = around(c, d);
        if (w.t1 - w.t0 < 4 || w.hi - w.lo == d - c) break;
        Evidence one, both;
        if (!fit(w.lo, c, d, w.hi, w.t0, w.t1, &both) || (fit(w.lo, a, b, w.hi, w.t0, w.t1, &one) && both.l_can < one.l_can)) break;
        out.insert(k);
        k += step;
      }
    }
    for (size_t i = 0, k = 0; i != num_words; ++i) {
      if (on[i] && out.count(static_cast<int32_t>(k++))) on[i] = false;
    }
    std::vector<bool> keep(now.words.size(), true);
    for (int32_t k : out) keep[k] = false;
    now = PartOf(now, keep);
    const int32_t n = static_cast<int32_t>(now.sounds.size());
    if (!fit(0, n, n, n, 0, rows, &score)) break;
  }
  if (std::count(on.begin(), on.end(), false) == 0) return {};
  return on;
}

PronunciationScorer::Started PronunciationScorer::Impl::Start(
    const Prepared &p, const std::vector<ModelOutput> &outputs, const Target &whole,
    float strictness) const {
  const Target &asked = p.said.empty() ? whole : p.part;
  Started st;
  PronunciationResult &r = st.result;
  if (!p.error.empty()) {
    r.error = p.error;
    return st;
  }
  if (outputs.size() != p.plan.runs.size()) {
    r.error = "Finish needs one model output per planned run";
    return st;
  }
  st.acoustic = AcousticModel::Combine(p.plan, outputs);
  AcousticOutput &ac = st.acoustic;
  if (static_cast<size_t>(ac.vocab) != tokens_.size()) {
    r.error = "the model gave " + std::to_string(ac.vocab) +
              " output tokens and the bundle has " + std::to_string(tokens_.size()) +
              "; the two files do not belong together";
    return st;
  }
  double t1 = NowMs();
  if (judge_) ac.log_probs_model = ac.log_probs;
  ac.evidence = std::make_shared<FirstEvidence>();
  if (has_adapter_) {
    adapter_.Apply(&ac.log_probs, ac.num_frames, ac.vocab);
    if (!ac.log_probs_alone.empty()) {
      adapter_.Apply(&ac.log_probs_alone, ac.num_frames, ac.vocab);
    }
  }
  double t2 = NowMs();
  st.said = Skipped(ac, asked);
  if (!st.said.empty()) {  // a word or two skipped: the others are scored without them
    st.part = PartOf(asked, st.said);
    if (!p.said.empty()) {
      size_t at = 0;
      std::vector<bool> said = p.said;
      for (size_t k = 0; k != said.size(); ++k) {
        if (said[k]) said[k] = st.said[at++];
      }
      st.said = std::move(said);
    }
  } else if (!p.said.empty()) {
    st.said = p.said;
    st.part = p.part;
  }
  const Target &target = st.said.empty() ? whole : st.part;
  Pass first = EvaluateRows(p, ac, target, strictness, false);
  r = std::move(first.result);
  st.half = std::move(first.half);
  if (!r.error.empty()) return st;
  ReadAnotherWay(p, target, strictness, &st);
  r.ms_adapter = t2 - t1;
  ChooseWords(target, &st);
  PlanAgain(p, target, &st);
  return st;
}

// A second listen (pronunciada/again.py). The rows of the model lie 20 ms
// apart and the model works on pairs of them, so where a recording begins
// decides which slice of a sound each pair covers, and a word that is hard to
// judge can change a lot with it. Such a word is heard again with the pairs a
// third later and, unless that agrees with the first listen, once more with the
// pairs a third earlier, only the part of the recording around it.
static const int32_t kAgainRow = 320;
static const int32_t kAgainShifts[] = {213, -213};
static const double kAgainLow = 0.02, kAgainHigh = 0.8;
// between these the further listens count in full, towards the ends they fade
// out, so that no score jumps where the band ends
static const double kAgainFullLow = 0.04, kAgainFullHigh = 0.7;
// the speech model works on blocks of 2, 4 and 8 rows, so a cut has to fall on
// one of them
static const int32_t kAgainBlock = 8;
static const int32_t kAgainKeep = 10, kAgainContext = 40;
// log-odds between the first two listens below which a word needs no third one
static const double kAgainAgree = 0.5;

static double AgainLogit(double x) {
  x = Clip(x, 1e-4, 1 - 1e-4);
  return std::log(x / (1 - x));
}

// The words' probabilities; a word that was not said cannot pass.
static std::vector<double> WordProbs(const PronunciationResult &r) {
  std::vector<double> p;
  for (const WordScore &w : r.words) p.push_back(w.omitted ? std::min(w.prob, kOmittedMax) : w.prob);
  return p;
}

void PronunciationScorer::Impl::ChooseWords(const Target &target, Started *st) const {
  const char *set = std::getenv("PRONUNCIADA_AGAIN");
  std::string off = set ? set : "";
  for (char &c : off) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  PronunciationResult r = st->half;
  Settle(target, WordProbs(r), &r);
  if (off == "0" || off == "off" || off == "false" || off == "no" || !r.parts.judged || r.parts.not_heard) return;
  for (int32_t k = 0; k != static_cast<int32_t>(r.words.size()); ++k) {
    const WordScore &w = r.words[k];
    if (!(w.prob > kAgainLow && w.prob < kAgainHigh)) continue;
    bool read = false;  // scored against another reading: left as it is
    for (const Started::Read &x : st->read) read = read || x.word == k;
    if (read) continue;
    st->words.push_back(k);
  }
}

void PronunciationScorer::Impl::PlanAgain(const Prepared &p, const Target &target,
                                          Started *st) const {
  st->plan.runs.clear();
  st->spans.clear();
  if (st->words.empty() || st->heard.size() == std::size(kAgainShifts)) return;
  const PronunciationResult &r = st->half;
  const int32_t shift = kAgainShifts[st->heard.size()];
  int32_t rows = st->acoustic.num_frames;
  const float *wav = p.samples.data();
  int32_t n = static_cast<int32_t>(p.samples.size());
  int32_t before = 0, after = 0;
  EdgePad(wav, n, pad_, &before, &after);
  int32_t lead = before;
  after = std::max(after, 1);
  std::vector<std::vector<float>> heads = AcousticModel::LeadIns(
      wav, n, pad_, carriers_.recordings.empty() ? nullptr : &carriers_);
  if (before == 0) before = heads.empty() ? kAgainBlock : 1;
  if (!heads.empty()) {
    int32_t gap = std::max(before, static_cast<int32_t>(std::nearbyint(
                                       carriers_.gap_s * AcousticModel::kSampleRate / kAgainRow)));
    for (std::vector<float> &h : heads) {
      h.resize(h.size() + static_cast<size_t>(gap - before) * kAgainRow, 0.0f);
    }
    st->whole = true;
    st->spans.emplace_back(0, rows);
  } else {
    heads.emplace_back();
    auto row = [](double t) {
      return static_cast<int32_t>(std::nearbyint((t - AcousticModel::kTimeOffset) /
                                                 AcousticModel::kFrameShift));
    };
    for (int32_t k : st->words) {
      const TargetWord &tw = target.words[k];
      int32_t a = rows, b = 0;
      for (int32_t i = tw.first_sound; i != tw.end_sound; ++i) {
        a = std::min(a, row(r.sounds[i].start));
        b = std::max(b, row(r.sounds[i].end));
      }
      a = std::max(0, a - kAgainKeep);
      b = std::min(rows, b + kAgainKeep);
      if (!st->spans.empty() && a - st->spans.back().second <= 2 * kAgainContext) {
        st->spans.back().second = std::max(st->spans.back().second, b);
      } else {
        st->spans.emplace_back(a, b);
      }
    }
    std::vector<std::pair<int32_t, int32_t>> &sp = st->spans;
    sp.erase(std::remove_if(sp.begin(), sp.end(),
                            [](const std::pair<int32_t, int32_t> &x) { return x.second <= x.first; }),
             sp.end());
  }
  int32_t all = (n + kAgainRow - 1) / kAgainRow;
  st->heads = static_cast<int32_t>(heads.size());
  for (const auto &span : st->spans) {
    int32_t first = std::max(0, span.first - kAgainContext);
    if (first > 0) first = std::max(0, first - (first + lead) % kAgainBlock);
    int32_t last = std::min(all, span.second + kAgainContext);
    int32_t k = first == 0 ? before : 0;  // rows of silence around the recording
    int32_t m = last == all ? after : 0;
    int32_t lo = (first - k) * kAgainRow - shift;
    int32_t hi = (last + m) * kAgainRow + kAgainRow / 2 - shift;
    std::vector<float> x(hi - lo, 0.0f);
    int32_t s = std::max(lo, 0), e = std::min(hi, n);
    if (e > s) std::copy(wav + s, wav + e, x.begin() + (s - lo));
    for (const std::vector<float> &h : heads) {
      std::vector<float> y(h);
      y.insert(y.end(), x.begin(), x.end());
      ModelRun run;
      run.skip = span.first - first + k + static_cast<int32_t>(h.size()) / kAgainRow;
      run.keep = span.second - span.first;
      run.features = ComputeFbank(y.data(), static_cast<int32_t>(y.size()), &run.num_fbank);
      st->plan.runs.push_back(std::move(run));
    }
  }
}

// What the further listens add to the log-odds of a word, its sounds and its
// syllables, so that each becomes the mean of all listens; NaN = no value.
struct AgainStep {
  double word = kNaN, tone = kNaN;
  std::vector<double> sounds, syllables, syllable_tones;
};

static void Move(double *p, double step) {
  if (*p < 0 || step != step) return;
  *p = Clip(Sigmoid(AgainLogit(*p) + step), 1e-4, 1 - 1e-4);
}

void PronunciationScorer::Impl::ListenAgain(const Prepared &p,
                                            const std::vector<ModelOutput> &outputs,
                                            const Target &whole, Started *st) const {
  const Target &target = st->said.empty() ? whole : st->part;
  if (!st->result.error.empty() || st->plan.runs.empty()) return;
  if (outputs.size() != st->plan.runs.size()) {
    st->result = PronunciationResult();
    st->result.error = "ListenAgain needs one model output per planned run";
    st->plan.runs.clear();
    return;
  }
  AcousticOutput ac = st->acoustic;
  ac.again = true;
  ac.log_probs_alone.clear();
  ac.log_probs = ac.log_probs_model;
  size_t at = 0;
  for (const auto &span : st->spans) {
    ModelPlan plan;
    std::vector<ModelOutput> outs;
    for (int32_t h = 0; h != st->heads; ++h, ++at) {
      ModelRun run;
      run.skip = st->plan.runs[at].skip;
      run.keep = st->plan.runs[at].keep;
      run.num_fbank = st->plan.runs[at].num_fbank;
      plan.runs.push_back(std::move(run));
      outs.push_back(outputs[at]);
    }
    AcousticOutput part = AcousticModel::Combine(plan, outs);
    if (part.num_frames != span.second - span.first || part.vocab != ac.vocab ||
        part.layer_dim != ac.layer_dim) {
      throw std::runtime_error("the model outputs of a further listen have another shape than those of the first");
    }
    std::copy(part.log_probs.begin(), part.log_probs.end(),
              ac.log_probs.begin() + static_cast<size_t>(span.first) * ac.vocab);
    for (const auto &kv : part.layers) {
      std::copy(kv.second.begin(), kv.second.end(),
                ac.layers.at(kv.first).begin() +
                    static_cast<size_t>(span.first) * ac.layer_dim.at(kv.first));
    }
  }
  if (!st->whole) ac.changed = st->spans;
  ac.log_probs_model = ac.log_probs;
  if (has_adapter_) adapter_.Apply(&ac.log_probs, ac.num_frames, ac.vocab);
  Pass x = EvaluateRows(p, ac, target, kDecideAt, true);
  if (!x.half.error.empty()) {
    st->result = std::move(x.half);
    st->plan.runs.clear();
    return;
  }
  Settle(target, WordProbs(x.half), &x.half);
  st->heard.push_back({std::move(x.half), st->words});
  // the words that still need another listen
  PronunciationResult first = st->half;
  Settle(target, WordProbs(first), &first);
  const PronunciationResult &last = st->heard.back().result;
  std::vector<int32_t> open;
  for (int32_t k : st->words) {
    if (std::abs(AgainLogit(last.words[k].prob) - AgainLogit(first.words[k].prob)) >= kAgainAgree) {
      open.push_back(k);
    }
  }
  st->words = std::move(open);
  PlanAgain(p, target, st);
}

static void HeardTones(const Target &target, PronunciationResult *r);

PronunciationResult PronunciationScorer::Impl::End(const Prepared &p, Started st,
                                                   const Target &whole) const {
  const Target &target = st.said.empty() ? whole : st.part;
  if (!st.result.error.empty()) return std::move(st.result);
  Pass x;
  x.result = std::move(st.result);
  x.half = std::move(st.half);
  if (!st.heard.empty()) {
    PronunciationResult first = x.half;
    Settle(target, WordProbs(first), &first);
    for (int32_t k : st.heard[0].words) {
      const WordScore &w = first.words[k];
      std::vector<const PronunciationResult *> heard;
      for (const Started::Heard &h : st.heard) {
        if (std::count(h.words.begin(), h.words.end(), k)) heard.push_back(&h.result);
      }
      // the change fades out towards the ends of the band
      const double share =
          Clip(std::min((w.prob - kAgainLow) / (kAgainFullLow - kAgainLow),
                        (kAgainHigh - w.prob) / (kAgainHigh - kAgainFullHigh)),
               0.0, 1.0);
      auto step = [&](auto value) {
        double p0 = value(first);
        if (p0 < 0) return kNaN;
        double sum = AgainLogit(p0);
        for (const PronunciationResult *h : heard) {
          double v = value(*h);
          if (v < 0) return kNaN;
          sum += AgainLogit(v);
        }
        return share * (sum / (1 + heard.size()) - AgainLogit(p0));
      };
      using R = const PronunciationResult &;
      double word = step([k](R r) { return r.words[k].prob; });
      double tone = step([k](R r) { return r.words[k].tone_prob; });
      std::vector<double> sound(first.sounds.size(), kNaN);
      std::vector<double> character(first.syllables.size(), kNaN), tones = character;
      for (int32_t i = w.first_sound; i != w.first_sound + w.num_sounds; ++i) {
        sound[i] = step([i](R r) { return r.sounds[i].prob; });
      }
      for (int32_t i = w.first_syllable; i != w.first_syllable + w.num_syllables; ++i) {
        character[i] = step([i](R r) { return r.syllables[i].prob; });
        tones[i] = step([i](R r) { return r.syllables[i].tone_prob; });
      }
      for (PronunciationResult *r : {&x.half, &x.result}) {
        Move(&r->words[k].prob, word);
        Move(&r->words[k].tone_prob, tone);
        for (size_t i = 0; i != sound.size(); ++i) Move(&r->sounds[i].prob, sound[i]);
        for (size_t i = 0; i != tones.size(); ++i) {
          Move(&r->syllables[i].prob, character[i]);
          Move(&r->syllables[i].tone_prob, tones[i]);
        }
      }
    }
  }
  SettleBoth(target, st.read, &x, st.has_all_read ? &st.all_read : nullptr);
  Close(p, &x.result);
  HeardTones(target, &x.result);
  if (!st.said.empty()) PutBack(whole, st.said, &x.result);
  return std::move(x.result);
}

PronunciationScorer::Impl::Pass PronunciationScorer::Impl::EvaluateRows(
    const Prepared &p, const AcousticOutput &ac, const Target &target, float strictness,
    bool second) const {
  static const float kNoSamples = 0.0f;  // an empty recording still has a place
  const float *wav = p.samples.empty() ? &kNoSamples : p.samples.data();
  int32_t n = static_cast<int32_t>(p.samples.size());
  double dur = static_cast<double>(n) / AcousticModel::kSampleRate;
  return Evaluate(ac.log_probs.data(), ac.num_frames, dur, target, strictness, &ac, wav, n,
                  second, p.lead, p.num_samples);
}

// Round 20 (Spanish numbers): a word below 0.9 that has other readings is
// scored against each of them on the same posteriors; the word-level values of
// the best are kept (sounds, syllables and times keep the first pass).
void PronunciationScorer::Impl::ReadAnotherWay(const Prepared &p, const Target &target,
                                               float strictness, Started *st) const {
  if (!word_alternatives_) return;
  const double kGate = 0.9;
  const int32_t kMaxWords = 4, kMaxReadings = 3;
  const double from = lang_ == "en" || lang_ == "ja" || lang_ == "ro" ? 0.9 : 0.0;  // r20.py TAKE_FROM
  PronunciationResult first = st->half;
  Settle(target, WordProbs(first), &first);
  int32_t done = 0;
  for (int32_t wi = 0; wi != static_cast<int32_t>(target.words.size()); ++wi) {
    if (done >= kMaxWords) break;
    if (!(first.words[wi].prob < kGate) || target.words[wi].alternatives.empty()) continue;
    double best = first.words[wi].prob;
    Started::Read read;
    bool better = false;
    int32_t tried = 0;
    for (const WordReading &rd : target.words[wi].alternatives) {
      if (tried++ >= kMaxReadings) break;
      Target t2 = ReplaceWord(target, wi, rd);
      Pass x = EvaluateRows(p, st->acoustic, t2, strictness, true);
      if (!x.result.error.empty()) continue;
      SettleBoth(t2, {}, &x);
      if (x.half.words[wi].prob > best && x.half.words[wi].prob >= from) {
        best = x.half.words[wi].prob;
        read.word = wi;
        read.reading = &rd;
        read.result = std::move(x.result);
        read.half = std::move(x.half);
        better = true;
      }
    }
    if (better) st->read.push_back(std::move(read));
    ++done;
  }
  if (st->read.size() < 2) return;
  // the sentence with every winning reading in it
  Target all = target;
  for (const Started::Read &rd : st->read) all = ReplaceWord(all, rd.word, *rd.reading);
  Pass x = EvaluateRows(p, st->acoustic, all, strictness, true);
  if (!x.result.error.empty()) return;
  SettleBoth(all, {}, &x);
  st->all_read.result = std::move(x.result);
  st->all_read.half = std::move(x.half);
  st->has_all_read = true;
}

void PronunciationScorer::Impl::SettleBoth(const Target &target,
                                           const std::vector<Started::Read> &read,
                                           Pass *x, const Started::Read *whole) const {
  Settle(target, WordProbs(x->half), &x->half);
  Settle(target, WordProbs(x->half), &x->result);
  for (const Started::Read &rd : read) {
    for (bool half : {true, false}) {
      PronunciationResult &r = half ? x->half : x->result;
      const PronunciationResult &other = half ? rd.half : rd.result;
      WordScore &w = r.words[rd.word];
      const WordScore &best = other.words[rd.word];
      w.prob = best.prob;
      w.sounds_prob = best.sounds_prob;
      w.stress_prob = best.stress_prob;
      w.tone_prob = best.tone_prob;
      w.present_prob = best.present_prob;
      w.omitted = best.omitted;
      w.length_prob = best.length_prob;
      w.score = best.score;
    }
  }
  if (read.empty()) return;
  // and then the sentence was said with them in it
  if (!whole) whole = &read[0];
  for (bool half : {true, false}) {
    PronunciationResult &r = half ? x->half : x->result;
    const PronunciationResult &other = half ? whole->half : whole->result;
    // the words beside it were weighed against the wrong sounds
    for (size_t i = 0; i < r.words.size() && i < other.words.size(); ++i) {
      bool replaced = false;
      for (const Started::Read &rd : read) replaced = replaced || rd.word == static_cast<int32_t>(i);
      WordScore &w = r.words[i];
      const WordScore &o = other.words[i];
      if (replaced || !(o.prob > w.prob) || o.num_sounds != w.num_sounds || o.num_syllables != w.num_syllables) continue;
      for (int32_t k = 0; k != w.num_sounds; ++k) r.sounds[w.first_sound + k] = other.sounds[o.first_sound + k];
      for (int32_t k = 0; k != w.num_syllables; ++k) {
        SyllableScore &q = r.syllables[w.first_syllable + k];
        const int32_t kept = q.first_sound;
        q = other.syllables[o.first_syllable + k];
        q.first_sound = kept;
      }
      const int32_t first_sound = w.first_sound, first_syllable = w.first_syllable;
      w = o;
      w.first_sound = first_sound;
      w.first_syllable = first_syllable;
    }
    int32_t gone = 0;
    for (const WordScore &w : r.words) gone += w.omitted;
    r.completeness = 1.0 - static_cast<double>(gone) / r.words.size();
    if (r.words.size() != 1 && !(other.prob > r.prob)) continue;
    r.prob = other.prob;
    r.accuracy = other.accuracy;
    r.fluency = other.fluency;
    r.prosodic = other.prosodic;
    r.total = other.total;
  }
}

void PronunciationScorer::Impl::Close(const Prepared &p, PronunciationResult *result) const {
  PronunciationResult &r = *result;
  int32_t n = static_cast<int32_t>(p.samples.size());
  double clip_s = static_cast<double>(p.num_samples) / AcousticModel::kSampleRate;
  if (n != p.num_samples) {
    // silence was added at an edge: back to the clip's own times
    double lead_s = static_cast<double>(p.lead) / AcousticModel::kSampleRate;
    auto own = [&](double *t) { *t = Round3(std::min(std::max(*t - lead_s, 0.0), clip_s)); };
    for (auto &w : r.words) own(&w.start), own(&w.end);
    for (auto &s : r.syllables) own(&s.start), own(&s.end);
    for (auto &s : r.sounds) own(&s.start), own(&s.end);
  }
  std::vector<std::string> warn;
  if (clip_s < kMinAudioS) {
    char buf[64];
    snprintf(buf, sizeof(buf), "audio is very short (%s s)",
             FormatDouble("%.2f", clip_s).c_str());
    warn.push_back(buf);
  }
  float peak = 0.0f;
  for (float v : p.samples) peak = std::max(peak, std::fabs(v));
  if (p.num_samples == 0 || peak < kSilencePeak) warn.push_back("audio is silent");
  r.warnings.insert(r.warnings.begin(), warn.begin(), warn.end());
}

// True when the recording holds none of the text's sounds: the model's own
// greedy reading has fewer than a fifth as many sounds as the text, or no more
// sounds than the text while no expected sound reaches a posterior of 0.3
// (pronunciada.scorer._not_heard; PRONUNCIADA_NOT_HEARD=0 turns it off).
// A prompt of at most this many words, or this many syllables, is a short
// phrase (pronunciada/scorer.py SHORT_PROMPT_WORDS, SHORT_PROMPT_SYLLABLES).
static const double kLoneScoreFloor = 3.0;  // scorer.py LONE_SCORE_FLOOR
static const int32_t kShortPromptWords = 4;
static const int32_t kShortPromptSyllables = 8;

static bool ShortPrompt(const Target &target) {
  return static_cast<int32_t>(target.words.size()) <= kShortPromptWords ||
         static_cast<int32_t>(target.syllables.size()) <= kShortPromptSyllables;
}

static bool NotHeard(const float *lp, int32_t T, int32_t V,
                     const std::vector<double> &peak_post, int32_t n_ref) {
  const char *off = std::getenv("PRONUNCIADA_NOT_HEARD");
  if ((off && std::string(off) == "0") || n_ref <= 0) return false;
  int32_t n_dec = 0, prev = -1;
  for (int32_t t = 0; t != T; ++t) {
    const float *row = lp + static_cast<size_t>(t) * V;
    int32_t id = static_cast<int32_t>(std::max_element(row, row + V) - row);
    if (id != prev && id >= 4) ++n_dec;  // ids 0-3 are not speech
    prev = id;
  }
  if (n_dec < 0.2 * n_ref) return true;
  double peak = 0.0;
  for (double v : peak_post) {
    if (std::isfinite(v)) peak = std::max(peak, v);
  }
  return n_dec <= n_ref && peak < 0.3;
}

// Whether the audio check of the package (pronunciada/quality.py: measure,
// issues) raises anything for this recording: clipped, too noisy, too quiet,
// too short for the prompt, or mostly silence.
static bool AudioIssue(const float *wav, int32_t n, int32_t n_syllables,
                       const std::string &lang) {
  const int32_t kFrame = 320;
  const double kDigitalSilenceDb = -90.0;
  auto round4 = [](double v) { return std::nearbyint(v * 1e4) / 1e4; };
  // clipped: samples at the rail, or runs of three at the recording's peak
  {
    float peak = 0.0f;
    for (int32_t i = 0; i != n; ++i) peak = std::max(peak, std::fabs(wav[i]));
    float near = static_cast<float>(static_cast<double>(peak) * 0.999);
    std::vector<char> bad(n, 0);
    for (int32_t i = 0; i != n; ++i) bad[i] = std::fabs(wav[i]) >= 0.99f;
    if (peak >= 0.1f) {
      for (int32_t i = 2; i < n; ++i) {
        if (std::fabs(wav[i]) >= near && std::fabs(wav[i - 1]) >= near &&
            std::fabs(wav[i - 2]) >= near) {
          bad[i] = bad[i - 1] = bad[i - 2] = 1;
        }
      }
    }
    int64_t count = 0;
    for (char b : bad) count += b;
    if (n && round4(static_cast<double>(count) / n) > 0.002) return true;
  }
  int32_t nf = n / kFrame;
  if (nf == 0) return true;
  std::vector<double> db(nf), buf(kFrame);
  for (int32_t f = 0; f != nf; ++f) {
    for (int32_t i = 0; i != kFrame; ++i) buf[i] = wav[f * kFrame + i];
    double m = SumPairwise(buf) / kFrame;
    for (double &v : buf) v = (v - m) * (v - m);
    db[f] = 10.0 * std::log10(SumPairwise(buf) / kFrame + 1e-12);
  }
  double p10 = Quantile(db, 0.10), loud = LoudLevel(db);
  std::vector<double> live;
  for (double v : db) {
    if (v > kDigitalSilenceDb) live.push_back(v);
  }
  double n10 = live.size() >= 5 ? Quantile(live, 0.10) : p10;
  double thr = std::max(loud - 30.0, p10 + 0.35 * (loud - p10));
  std::vector<char> sp(nf, 0);
  int32_t prev = -1;
  for (int32_t f = 0; f != nf; ++f) {
    if (!(db[f] >= thr)) continue;
    sp[f] = 1;
    // gaps of up to 5 frames between speech frames are bridged
    if (prev >= 0 && f - prev > 1 && f - prev <= 6) {
      for (int32_t k = prev + 1; k != f; ++k) sp[k] = 1;
    }
    prev = f;
  }
  if (loud < kDigitalSilenceDb) std::fill(sp.begin(), sp.end(), 0);
  int32_t n_sp = 0;
  std::vector<double> sdb;
  for (int32_t f = 0; f != nf; ++f) {
    if (sp[f]) {
      ++n_sp;
      sdb.push_back(db[f]);
    }
  }
  double speech_s = round4(n_sp * kFrame / 16000.0);
  if (n_sp) {
    if (round4(loud - n10) < 12.1) return true;                    // too noisy
    if (round4(SumPairwise(sdb) / n_sp) < -69.1) return true;     // too quiet
  }
  if (n_syllables <= 0) {
    return round4(static_cast<double>(n_sp) / nf) < 0.312 || speech_s < 0.3;
  }
  static const std::map<std::string, double> kSecPerSyllable = {
      {"de", 0.183}, {"en", 0.192}, {"es", 0.154}, {"fr", 0.171}, {"it", 0.138},
      {"ja", 0.122}, {"ko", 0.167}, {"pt", 0.167}, {"ru", 0.158}, {"zh", 0.185},
      {"nl", 0.160}, {"pl", 0.172}, {"cs", 0.175}, {"sk", 0.176}, {"sv", 0.221},
      {"nb", 0.181}, {"tr", 0.153}, {"hu", 0.157}, {"fi", 0.160}, {"uk", 0.186},
      {"bg", 0.155}, {"hr", 0.166}, {"ca", 0.167}, {"el", 0.138}, {"hi", 0.199},
      {"th", 0.217}, {"id", 0.171}, {"ms", 0.170}, {"sw", 0.176}, {"fil", 0.177},
      {"ar", 0.126}, {"da", 0.168}, {"he", 0.169}, {"ro", 0.161}, {"vi", 0.237}};
  auto it = kSecPerSyllable.find(lang);
  double exp = round4(n_syllables * (it == kSecPerSyllable.end() ? 0.2 : it->second));
  if (round4(speech_s / exp) < 0.716) return true;                // too short
  if (exp <= 1.5) return speech_s < std::min(0.3, 0.716 * exp);   // a word: is its speech there
  return round4(static_cast<double>(n_sp) / nf) < 0.312 || speech_s < 0.3;
}

// Log-odds to take off a prompt of one word of which only the beginning or the
// end was said: the first or the last third of its sounds has no trace in the
// recording (pronunciada/mismatch.py half_said).
static double HalfSaid(const std::vector<double> &llr_del) {
  constexpr double kHalf = 2.5;
  size_t n = llr_del.size();
  if (n < 4) return 0.0;
  size_t m = std::max<size_t>(2, (3 * n + 9) / 10);
  double a = std::accumulate(llr_del.begin(), llr_del.begin() + m, 0.0) / m;
  double b = std::accumulate(llr_del.end() - m, llr_del.end(), 0.0) / m;
  return std::max(0.0, -kHalf - std::min(a, b));
}

// Edits per symbol of the text between the symbols heard and the text's, against
// the best-fitting stretch of the recording (pronunciada/mismatch.py).
static double Mismatch(const std::vector<FreeToken> &heard,
                       const std::vector<int32_t> &want) {
  if (want.empty()) return 0.0;
  std::vector<int32_t> d(heard.size() + 1, 0), next(heard.size() + 1);
  for (size_t i = 1; i <= want.size(); ++i) {
    next[0] = static_cast<int32_t>(i);
    for (size_t j = 1; j <= heard.size(); ++j) {
      next[j] = std::min({d[j] + 1, next[j - 1] + 1,
                          d[j - 1] + (heard[j - 1].token != want[i - 1])});
    }
    std::swap(d, next);
  }
  return static_cast<double>(*std::min_element(d.begin(), d.end())) / want.size();
}

static double LowerBy(double p, double by) {
  if (by <= 0) return p;
  double q = std::min(std::max(p, 1e-6), 1 - 1e-6);
  return 1.0 / (1.0 + std::exp(-(std::log(q / (1 - q)) - by)));
}

// True when the waveform itself shows that somebody spoke: the audio check
// raises nothing and the pitch tracker finds an unbroken voiced stretch of
// 50 ms or more. The no-speech rule does not fire on such a recording
// (pronunciada/scorer.py _clear_speech).
static bool ClearSpeech(const float *wav, int32_t n, int32_t n_syllables,
                        const std::string &lang, const PitchTrack &track) {
  const char *off = std::getenv("PRONUNCIADA_NOT_HEARD_WAVEFORM");
  if (off && std::string(off) == "0") return false;
  if (n_syllables > 1 && lang != "zh") return false;  // made for one vowel said alone
  if (AudioIssue(wav, n, n_syllables, lang)) return false;
  int32_t run = 0, best = 0;
  for (int32_t i = 0; i != track.NumFrames(); ++i) {
    run = (track.voiced[i] && track.f0[i] > 0) ? run + 1 : 0;
    best = std::max(best, run);
  }
  return best >= 5;
}

PronunciationResult PronunciationScorer::Impl::ScorePosteriors(
    const float *lp, int32_t T, double dur, const Target &target, float strictness) const {
  Pass x;
  if (!CheckDuration(dur, &x.result.error)) return x.result;
  x = Evaluate(lp, T, dur, target, strictness, nullptr, nullptr, 0);
  if (!x.result.error.empty()) return x.result;
  SettleBoth(target, {}, &x);
  return std::move(x.result);
}

PronunciationScorer::Impl::Pass PronunciationScorer::Impl::Evaluate(
    const float *lp, int32_t T, double dur, const Target &target,
    float strictness, const AcousticOutput *acoustic, const float *samples,
    int32_t num_samples, bool second, int32_t lead, int32_t clip_n) const {
  PronunciationResult r;
  auto failed = [&r] { return Pass{r, r}; };
  if (T < 0 || (T > 0 && !lp)) {
    r.error = "the number of frames is negative, or there are no frames";
    return failed();
  }
  if (strictness != strictness) {  // NaN would make every probability NaN
    r.error = "strictness must be a number from 0 to 1, got NaN";
    return failed();
  }
  if (!CheckTarget(target, &r.error)) return failed();
  int32_t V = static_cast<int32_t>(tokens_.size());
  std::vector<Slot> slots;
  if (!SlotsFromSounds(target.sounds, token_id_, &slots, &r.error)) return failed();
  r.warnings = target.warnings;

  // ---- evidence
  double t0 = NowMs();
  const bool listened = acoustic && acoustic->again && !acoustic->changed.empty();
  Evidence ev = listened ? Realign(acoustic->evidence->shown, acoustic->evidence->shown, lp, T, V,
                                   slots, tokens_, acoustic->changed, insertion_)
                         : ScoreSlots(lp, T, V, slots, tokens_, false, insertion_);
  FirstEvidence *keep = acoustic && !second ? acoustic->evidence.get() : nullptr;
  if (keep) keep->shown = ev;
  double t1 = NowMs();
  bool fits = ev.possible && ev.l_can > -1e5;
  if (!fits) {
    r.warnings.push_back("the text is too long for the audio (the expected "
                         "sounds cannot all fit)");
  }

  // ---- feature table and calibrators (Scorer._calibrate)
  FeatureContext ctx;
  ctx.tokens = &tokens_;
  ctx.token_id = &token_id_;
  ctx.classes = &classes_;
  ctx.native = has_native_ ? &native_ : nullptr;
  ctx.dist = &dist_;
  Table tab = PhoneTable(lp, T, V, target, ev, ctx, dur);
  int32_t n = tab.rows;
  int32_t nw = static_cast<int32_t>(target.words.size());
  // the universal sound model feeds the word and sentence levels
  std::vector<double> uzl(n), uzs(n), ureg(n);
  for (int32_t i = 0; i != n; ++i) {
    std::vector<double> row = universal_.Row(tab, i);
    universal_.Logits(row, &uzl[i], &uzs[i]);
    uzl[i] += universal_bias_;
    uzs[i] += universal_bias_;
    ureg[i] = universal_.Predict("reg", row);
  }
  // the probabilities shown come from the language's own sound model
  std::vector<double> zl = uzl, zs = uzs;
  if (has_sound_) {
    for (int32_t i = 0; i != n; ++i) {
      sound_.Logits(sound_.Row(tab, i), &zl[i], &zs[i]);
      zl[i] += sound_bias_;
      zs[i] += sound_bias_;
    }
  }
  std::vector<double> cap = CapLogits(tab);
  for (int32_t i = 0; i != n; ++i) {
    if (cap[i] == cap[i]) {
      zl[i] = Minimum(zl[i], cap[i]);
      zs[i] = Minimum(zs[i], cap[i]);
    }
  }
  // ---- the per-sound heads on the internal layers
  SoundVectors sv;
  std::vector<double> id_s;
  std::vector<std::string> id_cls;
  if ((!heads_.Empty() || has_identity_ || has_lang_id_) && acoustic && n) {
    std::vector<const std::vector<float> *> L;
    std::vector<int32_t> D;
    for (const char *k : {"enc1", "enc3", "enc5"}) {
      auto it = acoustic->layers.find(layer_output_.at(k));
      if (it == acoustic->layers.end()) break;
      L.push_back(&it->second);
      D.push_back(acoustic->layer_dim.at(layer_output_.at(k)));
    }
    if (L.size() == 3) {
      sv.num_sounds = n;
      sv.dim = D[0] + D[1] + D[2];
      sv.v.resize(static_cast<size_t>(n) * sv.dim);
      std::vector<std::pair<int32_t, int32_t>> win = SoundWindows(ev, T);
      for (int32_t i = 0; i != n; ++i) {
        float *o = &sv.v[static_cast<size_t>(i) * sv.dim];
        for (size_t l = 0; l != 3; ++l) {
          MeanFrames(*L[l], D[l], win[i].first, win[i].second, o);
          o += D[l];
        }
      }
      sv.SetContext();
    }
  }
  if (sv.num_sounds && !heads_.Empty()) {
    // composed with the shown log-odds (and the contrast evidence) by the minimum
    std::vector<double> hz = heads_.CapColumn(target, sv);
    for (int32_t i = 0; i != n; ++i) {
      if (!IsFinite(hz[i])) continue;
      zl[i] = Minimum(zl[i], hz[i]);
      zs[i] = Minimum(zs[i], hz[i]);
      cap[i] = IsFinite(cap[i]) ? std::min(cap[i], hz[i]) : hz[i];
    }
  }
  if (sv.num_sounds && has_identity_) identity_.Evidence(target, sv, &id_s, &id_cls);
  std::vector<double> lid_s;
  std::vector<std::string> lid_cls;
  if (sv.num_sounds && has_lang_id_) lang_id_.Evidence(target, sv, &lid_s, &lid_cls);
  // ---- tones and word stress, from the audio and the alignment
  PitchTrack track;
  std::vector<SyllableProsody> tones;
  bool have_track = false;
  const float *clip = samples ? samples + lead : nullptr;  // without added silence
  if (clip_n < 0) clip_n = num_samples;
  // the recording itself on the clock of the rows, without added silence
  const double clip_start = static_cast<double>(lead) / AcousticModel::kSampleRate;
  const double clip_end = clip_start + static_cast<double>(clip_n) / AcousticModel::kSampleRate;
  if ((prosody_ || delivery_) && samples) {
    track = TrackPitch(samples, num_samples, pitch_taps_, pitch_skip_);
    have_track = true;
  }
  if (prosody_ && samples && num_samples > 0) {
    tones = prosody_->Score(track, samples, num_samples, target, ev, acoustic);
  }
  bool is_tone = prosody_ && prosody_->IsTone();

  // ---- internal layers: per sound, per word, per utterance
  // the 0-2 and 0-10 scores; a second listen to a sentence needs only probabilities
  bool grades = delivery_ && acoustic && samples && !pitch_taps_.empty() &&
                !(acoustic->again && nw > 1);
  bool scores = grades && !second;  // with the measures of delivery and the pooled layers
  auto layer = [&](const std::string &key) -> const std::vector<float> * {
    auto it = acoustic->layers.find(layer_output_.at(key));
    return it == acoustic->layers.end() ? nullptr : &it->second;
  };
  auto dim_of = [&](const std::string &key) {
    return acoustic->layer_dim.at(layer_output_.at(key));
  };
  std::map<std::string, std::vector<float>> pooled;  // key -> mean ++ std
  std::map<std::string, std::vector<float>> sound_means;
  std::vector<std::pair<int32_t, int32_t>> segs = SpeechSegments(ev);
  if (grades) {
    for (const auto &kv : layer_output_) {
      const std::vector<float> *v = layer(kv.first);
      if (!v) continue;
      if (scores) pooled[kv.first] = PoolLayer(*v, T, dim_of(kv.first), segs);
      int32_t dim = dim_of(kv.first);
      std::vector<float> &m = sound_means[kv.first];
      m.resize(static_cast<size_t>(n) * dim);
      std::vector<std::pair<int32_t, int32_t>> win = SoundWindows(ev, T);
      for (int32_t i = 0; i != n; ++i) {
        MeanFrames(*v, dim, win[i].first, win[i].second, &m[static_cast<size_t>(i) * dim]);
      }
    }
  }
  // a projection of pooled vectors: z = ((x - mu) / sd) @ W + b
  auto project = [&](const Projection &p, const std::vector<std::vector<float>> &parts,
                     std::vector<double> *z) {
    std::vector<double> x;
    for (const auto &v : parts) x.insert(x.end(), v.begin(), v.end());
    size_t no = p.names.size();
    z->assign(no, 0.0);
    std::vector<double> zz(x.size());
    for (size_t i = 0; i != x.size(); ++i) zz[i] = (x[i] - p.mu[i]) / p.sd[i];
    for (size_t j = 0; j != no; ++j) {
      double acc = 0.0;
      for (size_t i = 0; i != x.size(); ++i) acc += zz[i] * p.w[i * no + j];
      (*z)[j] = acc + p.b[j];
    }
  };
  auto pooled_part = [&](const std::string &key) {
    size_t dot = key.find('.');
    const std::vector<float> &v = pooled.at(key.substr(0, dot));
    if (dot == std::string::npos) return v;
    size_t h = v.size() / 2;
    return key.substr(dot + 1) == "mean" ? std::vector<float>(v.begin(), v.begin() + h)
                                         : std::vector<float>(v.begin() + h, v.end());
  };

  // ---- the 0-2 sound score (English): per-sound layer inputs
  std::vector<double> sreg;      // reported 0-2 score
  std::vector<double> sblend;    // the score the word model reads
  std::vector<double> splen, spstr;
  if (grades && has_sound_score_) {
    int32_t d1 = dim_of("enc1"), d3 = dim_of("enc3"), d5 = dim_of("enc5");
    int32_t d = d1 + d3 + d5;
    std::vector<float> V(static_cast<size_t>(n) * d);
    for (int32_t i = 0; i != n; ++i) {
      float *o = &V[static_cast<size_t>(i) * d];
      o = std::copy_n(&sound_means["enc1"][static_cast<size_t>(i) * d1], d1, o);
      o = std::copy_n(&sound_means["enc3"][static_cast<size_t>(i) * d3], d3, o);
      std::copy_n(&sound_means["enc5"][static_cast<size_t>(i) * d5], d5, o);
    }
    // cosine to the native prototype of the expected sound (best over its
    // accepted variants), best cosine to any other sound, their margin
    int32_t np = static_cast<int32_t>(proto_index_.size());
    std::vector<double> pc(n, kNaN), po(n, kNaN), pm(n, kNaN), ph(n, 0.0);
    std::vector<float> z(d);
    for (int32_t i = 0; i != n; ++i) {
      double norm = 0.0;
      for (int32_t c = 0; c != d; ++c) {
        z[c] = (V[static_cast<size_t>(i) * d + c] - proto_mu_[c]) / proto_sd_[c];
        norm += static_cast<double>(z[c]) * z[c];
      }
      float nf = static_cast<float>(std::sqrt(norm)) + 1e-8f;
      for (float &v : z) v /= nf;
      std::vector<int32_t> acc;
      auto it = proto_index_.find(target.sounds[i].ipa);
      if (it != proto_index_.end()) acc.push_back(it->second);
      for (const auto &a : target.sounds[i].alts) {
        auto jt = proto_index_.find(a.first);
        if (jt != proto_index_.end()) acc.push_back(jt->second);
      }
      if (acc.empty()) continue;
      std::vector<float> cosv(np);
      for (int32_t q = 0; q != np; ++q) {
        float acc_c = 0.0f;
        for (int32_t c = 0; c != d; ++c) acc_c += z[c] * proto_p_[static_cast<size_t>(q) * d + c];
        cosv[q] = acc_c;
      }
      float ce = -INFINITY, bo = -1.0f;
      std::vector<char> mine(np, 0);
      for (int32_t q : acc) {
        ce = std::max(ce, cosv[q]);
        mine[q] = 1;
      }
      bool any_other = false;
      float best_other = -INFINITY;
      for (int32_t q = 0; q != np; ++q) {
        if (!mine[q]) {
          best_other = std::max(best_other, cosv[q]);
          any_other = true;
        }
      }
      if (any_other) bo = best_other;
      pc[i] = ce;
      po[i] = bo;
      pm[i] = ce - bo;  // in single precision, as production
      ph[i] = 1.0;
    }
    tab.num["proto_cos"] = pc;
    tab.num["proto_other"] = po;
    tab.num["proto_margin"] = pm;
    tab.num["proto_has"] = ph;
    // the sound with its neighbours, projected
    std::vector<double> cp(n), ca(n), cc(n);
    std::vector<float> x(3 * static_cast<size_t>(d));
    for (int32_t i = 0; i != n; ++i) {
      std::fill(x.begin(), x.end(), 0.0f);
      if (i > 0) std::copy_n(&V[static_cast<size_t>(i - 1) * d], d, x.begin());
      std::copy_n(&V[static_cast<size_t>(i) * d], d, x.begin() + d);
      if (i + 1 < n) std::copy_n(&V[static_cast<size_t>(i + 1) * d], d, x.begin() + 2 * d);
      double acc[3] = {0, 0, 0};
      for (size_t c = 0; c != x.size(); ++c) {
        float zc = (x[c] - ctx_mu_[c]) / ctx_sd_[c];
        for (int j = 0; j != 3; ++j) acc[j] += static_cast<double>(zc) * ctx_w_[c * 3 + j];
      }
      cp[i] = static_cast<float>(acc[0] + ctx_b_[0]);
      ca[i] = static_cast<float>(acc[1] + ctx_b_[1]);
      cc[i] = static_cast<float>(acc[2] + ctx_b_[2]);
    }
    tab.num["ctx_proj"] = cp;
    tab.num["ctx_any"] = ca;
    tab.num["ctx_clear"] = cc;
    sreg.resize(n);
    sblend.resize(n);
    splen.resize(n);
    spstr.resize(n);
    for (int32_t i = 0; i != n; ++i) {
      std::vector<double> row = sound_score_.Row(tab, i);
      double reg = sound_score_.Predict("reg", row);
      double pl = sound_score_.Predict("len", row);
      double ps = Minimum(sound_score_.Predict("str", row), pl);
      double bl = (Clip(reg, 0.0, 2.0) + sound_score_blend_ * (pl + ps)) /
                  (1.0 + sound_score_blend_);
      splen[i] = pl;
      spstr[i] = ps;
      sblend[i] = bl;
      sreg[i] = bl;
      if (has_sound_rank_ && sound_rank_weight_ > 0) {
        double lt2 = sound_rank_.Predict("lt2", row);
        sreg[i] = (bl + sound_rank_weight_ * 2.0 * (1.0 - lt2)) / (1.0 + sound_rank_weight_);
      }
    }
  }

  Table W = WordTable(tab, uzl, uzs, ureg);
  std::vector<double> wzl(nw), wzs(nw), wreg(nw);
  for (int32_t k = 0; k != nw; ++k) word_.Logits(word_.Row(W, k), &wzl[k], &wzs[k]);
  W.num["word_z_len"] = wzl;
  W.num["word_z_str"] = wzs;
  for (int32_t k = 0; k != nw; ++k) {
    wreg[k] = word_reg_.Predict("reg", word_reg_.Row(W, k));
  }
  Table S = SentenceTable(tab, uzl, uzs, ureg, W, wzl, wzs, wreg, dur);
  // ---- delivery measures, the 0-10 word score, the sentence inputs
  std::vector<double> wscore = wreg;  // reported 0-10 word score
  std::map<std::string, double> dv;
  if (scores) {
    DeliveryInput din;
    din.samples = samples;
    din.num_samples = num_samples;
    din.fbank = acoustic->fbank.data();
    din.num_fbank = acoustic->num_fbank;
    din.log_probs = lp;
    din.num_frames = T;
    din.vocab = V;
    din.target = &target;
    din.ev = &ev;
    din.token_id = &token_id_;
    din.track = have_track ? &track : nullptr;
    dv = DeliveryFeatures(din);
    if (!sentence_proj_.Empty()) {
      std::vector<std::vector<float>> parts;
      for (const std::string &k : sentence_proj_.layers) parts.push_back(pooled_part(k));
      std::vector<double> z;
      project(sentence_proj_, parts, &z);
      for (size_t j = 0; j != z.size(); ++j) dv[sentence_proj_.names[j]] = z[j];
    }
    for (const std::string &c : sentence_.NumColumns()) {
      auto it = dv.find(c);
      if (it != dv.end()) S.num[c] = {it->second};
    }
    if (has_word_score_) {
      // the word's own frames of the projection's layers, mean ++ std
      std::vector<std::pair<int32_t, int32_t>> spans = WordFrameSpans(target, ev, T);
      size_t no = word_score_proj_.names.size();
      std::vector<std::vector<double>> zcols(no, std::vector<double>(nw));
      for (int32_t k = 0; k != nw; ++k) {
        std::vector<int32_t> frames;
        for (int32_t t = spans[k].first; t < spans[k].second; ++t) frames.push_back(t);
        std::vector<std::vector<float>> parts;
        for (const std::string &key : word_score_proj_.layers) {
          int32_t dim = dim_of(key);
          std::vector<float> v(2 * static_cast<size_t>(dim));
          MeanStdFrames(*layer(key), dim, frames, v.data());
          parts.push_back(std::move(v));
        }
        std::vector<double> z;
        project(word_score_proj_, parts, &z);
        for (size_t j = 0; j != no; ++j) zcols[j][k] = z[j];
      }
      for (size_t j = 0; j != no; ++j) W.num[word_score_proj_.names[j]] = zcols[j];
      bool reads_ss = false;
      for (const std::string &c : word_score_.NumColumns()) reads_ss = reads_ss || c == "ss_mean";
      if (reads_ss) {
        // per word, from the sound-score model: mean and lowest score, lowest
        // P(strict) and P(lenient), share of sounds below 1.5
        std::vector<double> c0(nw, kNaN), c1(nw, kNaN), c2(nw, kNaN), c3(nw, kNaN), c4(nw, kNaN);
        if (!sblend.empty()) {
          for (int32_t k = 0; k != nw; ++k) {
            std::vector<double> b, below;
            double ps = kInf, pl = kInf;
            for (int32_t i = target.words[k].first_sound; i != target.words[k].end_sound; ++i) {
              if (!IsFinite(sblend[i])) continue;
              b.push_back(sblend[i]);
              below.push_back(sblend[i] < 1.5 ? 1.0 : 0.0);
              ps = std::min(ps, spstr[i]);
              pl = std::min(pl, splen[i]);
            }
            if (b.empty()) continue;
            c0[k] = SumPairwise(b) / b.size();
            c1[k] = *std::min_element(b.begin(), b.end());
            c2[k] = ps;
            c3[k] = pl;
            c4[k] = SumPairwise(below) / below.size();
          }
        }
        W.num["ss_mean"] = c0;
        W.num["ss_min"] = c1;
        W.num["ss_pstr_min"] = c2;
        W.num["ss_plen_min"] = c3;
        W.num["ss_share_below"] = c4;
      }
      for (int32_t k = 0; k != nw; ++k) {
        wscore[k] = word_score_.Predict("reg", word_score_.Row(W, k));
      }
    }
  }
  {
    if (!sblend.empty()) {
      // utterance summaries of the sound and word scores
      auto share = [](const std::vector<double> &v, double thr) {
        std::vector<double> b;
        for (double x : v) b.push_back(x < thr ? 1.0 : 0.0);
        return SumPairwise(b) / b.size();
      };
      auto mean = [](const std::vector<double> &v) { return SumPairwise(v) / v.size(); };
      std::vector<double> v, ps, pl, w;
      for (int32_t i = 0; i != n; ++i) {
        if (!IsFinite(sblend[i])) continue;
        v.push_back(sblend[i]);
        ps.push_back(spstr[i]);
        pl.push_back(splen[i]);
      }
      for (double x : wscore) {
        if (IsFinite(x)) w.push_back(x);
      }
      auto set = [&S](const char *k, double x) { S.num[k] = {x}; };
      if (!v.empty()) {
        set("u_ss_mean", mean(v));
        set("u_ss_min", *std::min_element(v.begin(), v.end()));
        set("u_ss_p10", Quantile(v, 0.10));
        set("u_ss_below15", share(v, 1.5));
        set("u_ss_below10", share(v, 1.0));
        set("u_pstr_mean", mean(ps));
        set("u_pstr_min", *std::min_element(ps.begin(), ps.end()));
        set("u_plen_mean", mean(pl));
        set("u_plen_min", *std::min_element(pl.begin(), pl.end()));
      }
      if (!w.empty()) {
        set("u_w_mean", mean(w));
        set("u_w_min", *std::min_element(w.begin(), w.end()));
        set("u_w_p10", Quantile(w, 0.10));
        set("u_w_below5", share(w, 5.0));
        set("u_w_below7", share(w, 7.0));
      }
    }
  }
  if (sreg.empty() && grades) {
    sreg = ureg;
    if (has_sound_) {
      for (int32_t i = 0; i != n; ++i) sreg[i] = sound_.Predict("reg", sound_.Row(tab, i));
    }
  }
  std::vector<double> srow = sentence_.Row(S, 0);
  double sent_zl = 0.0, sent_zs = 0.0;
  sentence_.Logits(srow, &sent_zl, &sent_zs);
  double sent_reg[4] = {kNaN, kNaN, kNaN, kNaN};
  double learner_u = kNaN;
  static const char *const kHeads[4] = {"reg_accuracy", "reg_fluency", "reg_prosodic",
                                        "reg_total"};
  if (grades) {
    for (int j = 0; j != 4; ++j) {
      if (sentence_.HasHead(kHeads[j])) sent_reg[j] = sentence_.Predict(kHeads[j], srow);
    }
  }
  if (scores) {
    if (seq_) {
      // the sequence head, blended into the 0-10 scores
      std::map<std::string, double> utt = dv;
      for (const auto &kv : S.num) utt[kv.first] = kv.second[0];
      std::map<std::string, std::vector<float>> means;
      for (const std::string &k : seq_->Layers()) means[k] = sound_means.at(k);
      SentenceHead::Output o = seq_->Run(means, tab, target, utt);
      if (o.ok) {
        for (int j = 0; j != 4; ++j) {
          sent_reg[j] = Clip((1 - seq_weight_) * sent_reg[j] + seq_weight_ * o.sentence[j],
                             0.0, 10.0);
        }
        if (seq_sound_weight_ != 0 && o.sound.size() == static_cast<size_t>(n)) {
          for (int32_t i = 0; i != n; ++i) {
            sreg[i] = Clip((1 - seq_sound_weight_) * sreg[i] + seq_sound_weight_ * o.sound[i],
                           0.0, 2.0);
          }
        }
        if (seq_word_weight_ != 0 && o.word.size() == static_cast<size_t>(nw)) {
          for (int32_t k = 0; k != nw; ++k) {
            if (IsFinite(o.word[k])) {
              wscore[k] = Clip((1 - seq_word_weight_) * wscore[k] + seq_word_weight_ * o.word[k],
                               0.0, 10.0);
            }
          }
        }
      }
    }
    // How far a recording is from the language's native speakers, by a linear
    // model on the pooled layers. False when a layer is missing.
    auto accent = [&](const std::vector<std::string> &names, const std::vector<double> &mu,
                      const std::vector<double> &sd, const std::vector<double> &w, double b,
                      const std::vector<double> &ref, double *u) {
      std::vector<double> x;
      for (const std::string &k : names) {
        auto it = pooled.find(k);
        if (it == pooled.end()) return false;
        x.insert(x.end(), it->second.begin(), it->second.end());
      }
      if (x.empty()) return false;
      double raw = 0.0;
      for (size_t i = 0; i != x.size(); ++i) raw += (x[i] - mu[i]) / sd[i] * w[i];
      *u = ((raw + b) - ref[0]) / ref[1];
      return true;
    };
    double u = 0.0;
    if (accent(nat_layers_, nat_mu_, nat_sd_, nat_w_, nat_b_, nat_ref_, &u)) {
      r.nativeness = 1.0 / (1.0 + std::exp(-(nat_calib_[0] * u + nat_calib_[1])));
      if (!nat_penalty_.empty()) {
        double pen = nat_penalty_[2] *
                     Clip((nat_penalty_[0] - u) / nat_penalty_[1], 0.0, 1.0);
        if (pen > 0) sent_reg[3] = Clip(sent_reg[3] - pen, 0.0, 10.0);
      }
    }
    if (accent(lrn_layers_, lrn_mu_, lrn_sd_, lrn_w_, lrn_b_, lrn_ref_, &u)) learner_u = u;
  }
  std::vector<double> s_zl = zl, s_zs(n);
  for (int32_t i = 0; i != n; ++i) s_zs[i] = Minimum(zs[i], zl[i]);
  if (!fits) {
    // nothing was said in a scorable way: every level gets the floor
    double lo = Logit(kProbClip);
    std::fill(s_zl.begin(), s_zl.end(), lo);
    std::fill(s_zs.begin(), s_zs.end(), lo);
    std::fill(wzl.begin(), wzl.end(), lo);
    std::fill(wzs.begin(), wzs.end(), lo);
    sent_zl = sent_zs = lo;
  }

  // German: the shown word log-odds recalibrated (pronunciada/word_lang.py)
  std::vector<double> wzl_shown = wzl, wzs_shown = wzs;
  if (!wl_coef_.empty()) {
    for (int32_t k = 0; k != nw; ++k) {
      double rest = wl_b0_;
      for (size_t f = 0; f != wl_features_.size(); ++f) {
        double x;
        if (wl_features_[f] == "log_n") {
          x = std::log(std::max(1.0, W.num.at("n_phones")[k]));
        } else {
          x = W.num.at(wl_features_[f])[k];
          x = x != x ? 0.0 : Clip(x, -wl_clip_, wl_clip_);
        }
        rest += wl_coef_[f + 1] * x;
      }
      if (target.words[k].oov) rest += wl_oov_shift_;
      double zlc = Clip(wzl[k], -wl_clip_, wl_clip_);
      double zsc = Clip(Minimum(wzs[k], wzl[k]), -wl_clip_, wl_clip_);
      wzl_shown[k] = wl_coef_[0] * zlc + rest;
      wzs_shown[k] = wl_coef_[0] * zsc + rest;
    }
  }
  const bool floored = nw == 1 && wzl[0] <= Logit(kProbClip) + 1e-9;
  // A prompt of one word: its word log-odds come from the model fitted on
  // words recorded alone (pronunciada/word_lone.py). Not when the word is at
  // the floor already.
  if (nw == 1 && fits && !floored && !lone_features_.empty()) {
    auto col = [&](const std::string &name) {
      auto it = W.num.find(name);
      return it == W.num.end() ? std::nan("") : it->second[0];
    };
    double np1 = std::max(col("n_phones"), 1.0);
    double zl_lone = lone_len_b_, zs_lone = lone_str_b_;
    for (size_t f = 0; f != lone_features_.size(); ++f) {
      const std::string &name = lone_features_[f];
      double x;
      if (name == "zl") {
        x = wzl[0];
      } else if (name == "zs") {
        x = Minimum(wzs[0], wzl[0]);
      } else if (name == "reg") {
        x = wscore[0];
      } else if (name == "log_n_phones") {
        x = std::log(np1);
      } else if (name == "frames_per_phone") {
        x = col("word_frames") / np1;
      } else {
        x = col(name);
        // a one-sound word has no second-lowest sound
        if (!IsFinite(x) && name.size() > 5 &&
            name.compare(name.size() - 5, 5, "_min2") == 0) {
          x = col(name.substr(0, name.size() - 1));
        }
      }
      double z = (x - lone_mu_[f]) / lone_sd_[f];
      z = IsFinite(z) ? Clip(z, -lone_clip_, lone_clip_) : 0.0;
      zl_lone += lone_len_[f] * z;
      zs_lone += lone_str_[f] * z;
    }
    wzl_shown[0] = zl_lone;
    wzs_shown[0] = Minimum(zs_lone, zl_lone);
  }
  // Japanese: the length channel, and what the word step reads
  LengthChannel::Result lres;
  bool have_len = has_length_ && fits && acoustic;
  if (have_len) {
    lres = length_.Score(target, ev, lp, T, V, acoustic->fbank.data(), acoustic->num_fbank,
                         sv.num_sounds ? &sv : nullptr);
  }
  bool use_step = !step_.empty() && !lid_s.empty() && fits;
  std::vector<int32_t> extra;
  if (use_step && step_.at("a_mm") != 0) extra = ExtraCounts(target, ev, tokens_);
  // Korean: the change of each word's log-odds from the identity evidence
  std::vector<double> ko_delta;
  if (lang_ == "ko" && !lid_s.empty()) ko_delta = lang_id_.KoreanDeltas(target, ev, lid_s, lid_cls);

  // The sounds of a word recorded on its own: the sentence-trained sound model
  // ranks them less well (pronunciada/sound_lone.py). Only the probability
  // shown changes; the lenient and strict values stay the shipped model's.
  std::vector<double> szl_shown = s_zl, szs_shown = s_zs;
  if (nw == 1 && n >= 2 && fits && !floored && !slone_features_.empty() && !sreg.empty()) {
    double mean_zl = 0.0, reg_sum = 0.0;
    for (double v : s_zl) mean_zl += v / n;
    int32_t reg_n = 0;
    for (double v : sreg) {
      if (IsFinite(v)) reg_sum += v, ++reg_n;
    }
    auto col = [&](const std::string &name) {
      auto it = W.num.find(name);
      return it == W.num.end() ? std::nan("") : it->second[0];
    };
    for (int32_t i = 0; i != n; ++i) {
      int32_t pi = i ? i - 1 : i, ni = i + 1 < n ? i + 1 : i;
      const std::map<std::string, double> v = {
          {"s_zl", s_zl[i]}, {"s_zs", s_zs[i]}, {"s_reg", sreg[i]},
          {"first", i == 0 ? 1.0 : 0.0}, {"last", i == n - 1 ? 1.0 : 0.0},
          {"log_n", std::log(static_cast<double>(n))},
          {"pos", static_cast<double>(i) / (n - 1)},
          {"prev_zl", s_zl[pi]}, {"next_zl", s_zl[ni]},
          {"prev_reg", sreg[pi]}, {"next_reg", sreg[ni]},
          {"w_zl", wzl[0]}, {"w_zs", Minimum(wzs[0], wzl[0])}, {"w_reg", wscore[0]},
          {"frames_per_phone", col("word_frames") / n},
          {"d_zl", s_zl[i] - mean_zl},
          {"d_reg", reg_n ? sreg[i] - reg_sum / reg_n : sreg[i]}};
      double zl1 = slone_len_b_ + slone_shift_, zs1 = slone_str_b_ + slone_shift_;
      for (size_t f = 0; f != slone_features_.size(); ++f) {
        auto it = v.find(slone_features_[f]);
        double x = it != v.end() ? it->second : col(slone_features_[f]);
        double z = (x - slone_mu_[f]) / slone_sd_[f];
        z = IsFinite(z) ? Clip(z, -slone_clip_, slone_clip_) : 0.0;
        zl1 += slone_len_[f] * z;
        zs1 += slone_str_[f] * z;
      }
      szl_shown[i] = zl1;
      szs_shown[i] = Minimum(zs1, zl1);
    }
  }
  // ---- noise or silence instead of the text (decided before the second
  // network, which is not run on it)
  // In digital silence the speech model may make up a vowel: the sound decides.
  bool silent = clip != nullptr;
  for (int32_t i = 0; silent && i < clip_n; ++i) silent = std::fabs(clip[i]) < kSilencePeak;
  bool not_heard = !(acoustic && acoustic->again) &&
                   (silent || NotHeard(lp, T, V, tab.num.at("peak_post"), n));
  if (not_heard && !silent && acoustic && !acoustic->log_probs_alone.empty()) {
    // A short clip heard after lead-in speech: the model's output is an
    // average over the recordings and flatter than its hearing of the clip
    // alone, which makes the rule fire on words that were said. The decision
    // is taken on the clip alone.
    const float *lp0 = acoustic->log_probs_alone.data();
    Evidence ev0 = ScoreSlots(lp0, T, V, slots, tokens_, false, insertion_);
    Table tab0 = PhoneTable(lp0, T, V, target, ev0, ctx, dur);
    not_heard = NotHeard(lp0, T, V, tab0.num.at("peak_post"), n);
  }
  if (not_heard && !silent && samples && !pitch_taps_.empty()) {
    if (!have_track) track = TrackPitch(samples, num_samples, pitch_taps_, pitch_skip_);
    if (ClearSpeech(clip, clip_n,
                    static_cast<int32_t>(target.syllables.size()), lang_, track)) {
      not_heard = false;
    }
  }
  Judge::Result jd;
  bool judged = judge_ && acoustic && !acoustic->log_probs_model.empty() && have_track && fits &&
                !not_heard &&
                judge_->Run(acoustic->log_probs_model.data(), T, V, target, slots, ctx, track,
                            *acoustic, dur, &jd, keep ? &keep->model : nullptr);
  if (judged && lang_ == "zh" && !tones.empty()) {
    // a tone that the text accepts too (Taiwan, sandhi) was heard: the judge is
    // asked for it, and the word takes the likelier of the two (judge.py as_heard)
    Target other = target;
    bool any = false;
    for (size_t si = 0; si < other.syllables.size() && si < tones.size(); ++si) {
      TargetSyllable &sy = other.syllables[si];
      int32_t heard = tones[si].tone_heard;
      if (!tones[si].tone_scored || heard == sy.tone ||
          std::find(sy.tone_alts.begin(), sy.tone_alts.end(), heard) == sy.tone_alts.end()) {
        continue;
      }
      sy.tone = heard;
      any = true;
    }
    Judge::Result more;
    if (any && judge_->Run(acoustic->log_probs_model.data(), T, V, other, slots, ctx, track,
                           *acoustic, dur, &more)) {
      for (size_t k = 0; k != target.words.size(); ++k) {
        const TargetWord &tw = target.words[k];
        bool changed = false;
        for (int32_t si = tw.first_syllable; si != tw.end_syllable; ++si) {
          changed = changed || other.syllables[si].tone != target.syllables[si].tone;
        }
        if (!changed || !(more.word[k] > jd.word[k])) continue;
        jd.word[k] = more.word[k];
        for (int32_t i = tw.first_sound; i != tw.end_sound; ++i) {
          jd.sound[i] = more.sound[i];
          jd.tone[i] = more.tone[i];
        }
      }
    }
  }

  if (not_heard) {
    r.warnings.push_back("none of the text's sounds was heard (noise or "
                         "silence); all scores are 0");
  }
  double other_sentence = 0.0, other_word = 0.0;  // log-odds lost when this looks like another text
  if (!mismatch_.empty() && !not_heard) {
    std::vector<int32_t> want;
    for (const Slot &slot : slots) {
      const std::vector<int32_t> &t = slot.alts[0].ids;
      want.insert(want.end(), t.begin(), t.end());
    }
    if (!want.empty()) {
      double m = Mismatch(ev.free_tokens, want);
      double more = mismatch_[2] / want.size();
      other_sentence = mismatch_[3] * std::max(0.0, m - mismatch_[0] - more);
      other_word = target.words.size() == 1
                       ? other_sentence
                       : mismatch_[3] * std::max(0.0, m - mismatch_[1] - more);
      if (other_sentence >= mismatch_[3] * mismatch_[4]) {
        r.warnings.push_back("the recording does not seem to be a reading of this text");
      }
    }
  }
  if (!not_heard && ShortPrompt(target) && n > 0) {
    // a word or a short phrase asked for, and a recording full of other speech
    double much = kMuchSlope *
                  std::max(0.0, (static_cast<double>(ev.free_tokens.size()) - kMuchFree) / n - kMuch);
    if (much > 0) {
      r.warnings.push_back("the recording holds much more speech than this text");
      other_sentence += much;
      other_word += much;
    }
    if (target.words.size() == 1) {
      double half = HalfSaid(tab.num.at("llr_del"));
      other_sentence += half;
      other_word += half;
    }
  }
  // the time after which the speech model hears no sound any more
  // (the model itself or the one adapted to the language, whichever hears longer)
  auto end_of_speech = [&](const float *from) {
    for (int32_t t = T; t-- > 0;) {
      const float *row = from + static_cast<size_t>(t) * V;
      if (std::max_element(row, row + V) - row >= 4) {  // ids 0-3 are not speech
        return static_cast<double>(FrameToTime(t) + kOverS);
      }
    }
    return static_cast<double>(kInf);
  };
  double over = end_of_speech(lp);
  if (acoustic && acoustic->log_probs_model.size() == static_cast<size_t>(T) * V) {
    over = std::max(over, end_of_speech(acoustic->log_probs_model.data()));
  }
  // ---- result (Scorer._assemble)
  const PronunciationResult base = r;
  auto assemble = [&](double s) {
  PronunciationResult r = base;
  r.strictness = s;
  const std::vector<double> &llr_del = tab.num.at("llr_del");
  r.sounds.resize(n);
  for (int32_t i = 0; i != n; ++i) {
    SoundScore &p = r.sounds[i];
    const SlotEvidence &e = ev.slots[i];
    p.ipa = target.sounds[i].ipa;
    p.prob = Sigmoid(BlendLogit(szl_shown[i], szs_shown[i], s));
    if (judged) {
      // the network's log-odds move with the strictness as the calibrators' do
      p.prob = judge_->Mix(p.prob, jd.sound[i] - judge_->SoundShift(),
                           (s - 0.5) * (Minimum(s_zs[i], s_zl[i]) - s_zl[i]));
    }
    p.prob_lenient = Sigmoid(s_zl[i]);
    p.prob_strict = Sigmoid(s_zs[i]);
    p.start = Round3(FrameToTime(e.start_frame));
    p.end = Round3(FrameToTime(e.end_frame));
    p.llr_sub = e.llr_sub;
    p.llr_del = e.llr_del;
    if (have_len && IsFinite(lres.prob[i])) {
      p.length_prob = lres.prob[i];
      p.length_expected = lres.expected[i];
    }
  }
  r.syllables.resize(target.syllables.size());
  r.words.resize(nw);
  // the span of a word or syllable: its sounds that have frames
  auto span = [&r](int32_t a, int32_t b, double fallback, double *st,
                   double *en) {
    bool any = false;
    for (int32_t i = a; i != b; ++i) {
      const SoundScore &x = r.sounds[i];
      if (x.end > x.start) {
        *st = any ? std::min(*st, x.start) : x.start;
        *en = any ? std::max(*en, x.end) : x.end;
        any = true;
      }
    }
    if (!any) *st = *en = fallback;
    return any;
  };
  // what the stress reliability rule needs about the whole recording
  bool use_rel = !rel_coef_.empty() && !is_tone && !prosody_word_coef_.empty() &&
                 !tones.empty();
  double rate = kNaN, snr = kNaN;
  if (use_rel) {
    bool any = false;
    double lo = 0.0, hi = 0.0;
    for (const TargetWord &tw : target.words) {
      double a = 0.0, b = 0.0;
      if (span(tw.first_sound, tw.end_sound, 0.0, &a, &b) && b > a) {
        lo = any ? std::min(lo, a) : a;
        hi = any ? std::max(hi, b) : b;
        any = true;
      }
    }
    if (any && hi - lo > 0) rate = target.syllables.size() / (hi - lo);
    snr = SnrDb(clip, clip_n);
  }
  for (int32_t k = 0; k != nw; ++k) {
    const TargetWord &tw = target.words[k];
    WordScore &w = r.words[k];
    w.text = tw.text;
    w.first_sound = tw.first_sound;
    w.num_sounds = tw.end_sound - tw.first_sound;
    w.first_syllable = tw.first_syllable;
    w.num_syllables = tw.end_syllable - tw.first_syllable;
    bool placed = span(tw.first_sound, tw.end_sound, r.sounds[tw.first_sound].start,
                       &w.start, &w.end);
    for (int32_t si = tw.first_syllable; si != tw.end_syllable; ++si) {
      const TargetSyllable &ts = target.syllables[si];
      SyllableScore &sy = r.syllables[si];
      sy.text = ts.text;
      sy.first_sound = ts.first_sound;
      sy.num_sounds = ts.end_sound - ts.first_sound;
      sy.tone_expected = ts.tone;
      sy.stress_expected = ts.stress;
      // none of its sounds was heard: where the last one ended
      double at = si == tw.first_syllable ? w.start : r.syllables[si - 1].end;
      span(ts.first_sound, ts.end_sound, at, &sy.start, &sy.end);
    }
    for (int32_t i = tw.first_sound; placed && i != tw.end_sound; ++i) {
      // a sound that was left out has no length; its place is inside the word
      SoundScore &x = r.sounds[i];
      if (x.end <= x.start) x.start = x.end = std::min(std::max(x.start, w.start), w.end);
    }
    w.sounds_prob = Sigmoid(BlendLogit(wzl_shown[k], Minimum(wzs_shown[k], wzl_shown[k]), s));
    double prob = w.sounds_prob;
    // tone or stress factor: from the word's scored syllables
    std::vector<double> pp;
    for (int32_t si = tw.first_syllable; si != tw.end_syllable; ++si) {
      if (si >= static_cast<int32_t>(tones.size())) break;
      if (tones[si].tone_scored) {
        r.syllables[si].tone_heard = tones[si].tone_heard;
        r.syllables[si].tone_prob = tones[si].tone_prob;
        pp.push_back(tones[si].tone_prob);
      }
      if (tones[si].stress_scored) {
        // the model's own value is under 0.5 for one right word in six (scorer.py
        // SYLLABLE_STRESS): shown so that 0.5 is where it is 0.1
        r.syllables[si].stress_prob = Sigmoid(AgainLogit(tones[si].stress_prob) + 2.2);
        pp.push_back(tones[si].stress_prob);
      }
    }
    if (!pp.empty()) {
      double &shown = is_tone ? w.tone_prob : w.stress_prob;
      if (!prosody_word_coef_.empty()) {
        shown = ProsodyWordFactor(pp, s);
        double factor = shown;
        if (use_rel) {
          // voiced share, voicing and energy of the pitch frames inside the word
          double voiced = 0.0;
          float voicing = 0.0f, energy = 0.0f;
          int32_t count = 0;
          for (int32_t i = 0; i != track.NumFrames(); ++i) {
            double t = i * 0.01 + 0.005;
            if (t >= w.start && t < w.end) {
              voiced += track.voiced[i] ? 1.0 : 0.0;
              voicing += track.voicing[i];
              energy += track.energy_db[i];
              ++count;
            }
          }
          std::vector<double> rel = {
              count ? voiced / count : kNaN,
              count ? static_cast<double>(voicing / static_cast<float>(count)) : kNaN,
              count ? static_cast<double>(energy / static_cast<float>(count)) : kNaN,
              std::log(static_cast<double>(std::max(1, w.num_syllables))), snr,
              rate};
          factor = StressReliabilityFactor(pp, rel, s);
        }
        prob = prob * factor;
      } else {
        shown = *std::min_element(pp.begin(), pp.end());
      }
    }
    if (have_len) {
      // the length factor (applied here unless the word step takes the evidence)
      std::vector<double> lv;
      for (int32_t i = tw.first_sound; i != tw.end_sound; ++i) {
        if (IsFinite(lres.prob[i])) lv.push_back(lres.prob[i]);
      }
      if (!lv.empty()) {
        w.length_prob = length_.WordFactor(lv, s);
        if (!use_step) prob *= w.length_prob;
      }
    }
    double p_con = 1.0;
    bool has_con = ContrastWordFactor(cap, tw.first_sound, tw.end_sound, s, &p_con);
    if (has_con) prob *= p_con;
    if (lang_ == "de" && !lid_s.empty()) {
      std::vector<double> ws(lid_s.begin() + tw.first_sound, lid_s.begin() + tw.end_sound);
      double f = 1.0;
      if (lang_id_.KneeFactor(ws, s, &f)) prob *= f;
    }
    if (!id_s.empty()) {
      // which sound was said: the identity rule moves the word probability
      std::vector<double> ws(id_s.begin() + tw.first_sound, id_s.begin() + tw.end_sound);
      std::vector<std::string> wc(id_cls.begin() + tw.first_sound, id_cls.begin() + tw.end_sound);
      double tone = is_tone && !pp.empty() && !prosody_word_coef_.empty() ? w.tone_prob : -1.0;
      prob = identity_.ApplyWord(ws, wc, prob, s, w.sounds_prob, tone, has_con ? p_con : -1.0);
    }
    w.present_prob = PresentProb(llr_del, tw.first_sound, tw.end_sound);
    prob = prob * w.present_prob;
    w.omitted = w.present_prob < 0.5;
    // in the silence added around the recording
    const bool outside =
        clip_n != num_samples && (w.start >= clip_end - kOutsideS ||
                                  w.end <= clip_start + kOutsideS);
    // or nothing was heard any more by then
    if (placed && nw > 1 && (outside || w.start >= over)) {
      w.present_prob = 0.0;
      w.omitted = true;
    }
    if (!ko_delta.empty()) {
      // shift the word's log-odds
      double pq = std::min(std::max(prob, 1e-6), 1 - 1e-6);
      double pn = 1.0 / (1.0 + std::exp(-(std::log(pq / (1 - pq)) + ko_delta[k])));
      prob *= pn / pq;
    }
    if (use_step) {
      // Japanese: a capped two-sided step on the word log-odds
      auto lg = [](double x) { return std::log(std::max(x, 1e-6) / std::max(1 - x, 1e-6)); };
      bool has_s = false, has_len_v = false, has_long = false;
      double smin = kInf, zlen = kInf, zlong = kInf;
      static const std::string kV = "aeiouyæøœɐɑɒɔɘəɛɜɞɤɨɪɯɵɶʉʊʌʏ";
      for (int32_t i = tw.first_sound; i != tw.end_sound; ++i) {
        if (IsFinite(lid_s[i])) {
          const char *pos = i == tw.end_sound - 1 ? "final" : i == tw.first_sound ? "first" : "mid";
          auto it = step_offsets_.find(lid_cls[i] + "|" + pos);
          smin = std::min(smin, lid_s[i] - (it == step_offsets_.end() ? step_offset_global_ : it->second));
          has_s = true;
        }
        if (have_len && IsFinite(lres.prob[i])) {
          zlen = std::min(zlen, lg(lres.prob[i]));
          has_len_v = true;
          std::vector<std::string> cp = SplitUtf8(target.sounds[i].ipa);
          if (lres.expected[i] == "long" && !cp.empty() && kV.find(cp[0]) != std::string::npos) {
            zlong = std::min(zlong, lg(lres.prob[i]));
            has_long = true;
          }
        }
      }
      double ins = kInf;
      bool has_ins = false;
      for (int32_t q = std::max(tw.first_sound - 1, 0); q < tw.end_sound - 1; ++q) {
        if (q < static_cast<int32_t>(ev.llr_ins.size()) && IsFinite(ev.llr_ins[q])) {
          ins = std::min(ins, ev.llr_ins[q]);
          has_ins = true;
        }
      }
      if (!has_ins) ins = 0.0;
      double u = step_.at("c0") - step_.at("a_mm") * (extra.empty() ? 0 : extra[k]);
      if (has_s) u += step_.at("a_id") * std::min(smin - step_.at("k_id"), 0.0);
      if (has_len_v) u += step_.at("a_len") * std::min(zlen - step_.at("k_len"), 0.0);
      if (has_long) u += step_.at("a_long") * std::min(zlong - step_.at("k_long"), 0.0);
      u += step_.at("a_ins") * std::min(ins - step_.at("k_ins"), 0.0);
      double st = std::min(u, step_.at("cap"));
      double pq = std::min(std::max(prob, 1e-6), 1 - 1e-6);
      double z = std::log(pq / (1 - pq)) + st;
      prob = 1.0 / (1.0 + std::exp(-std::max(std::min(z, 30.0), -30.0)));
    }
    if (has_uncertain_shift_ && tw.uncertain) {
      prob = ApplyShift(prob, uncertain_shift_);
    }
    if (judged) {
      prob = judge_->MixWord(prob, jd.word[k] - judge_->WordShift(nw),
                             (s - 0.5) * (Minimum(wzs[k], wzl[k]) - wzl[k]), nw);
      prob = judge_->Said(prob, w.present_prob);
    }
    w.prob = LowerBy(prob, other_word);
  }
  if (has_char_ && !tones.empty()) {
    CharScores(target, ev, tab, s_zl, s_zs, wzl, wzs, cap, tones, &r);
  }
  if (grades) {
    for (int32_t i = 0; i != n; ++i) {
      r.sounds[i].score = IsFinite(sreg[i]) ? Clip(sreg[i], 0.0, 2.0) : sreg[i];
    }
    for (int32_t k = 0; k != nw; ++k) {
      r.words[k].score = IsFinite(wscore[k]) ? Clip(wscore[k], 0.0, 10.0) : wscore[k];
    }
    // one word alone: a network with a scale of its own (scorer.py _judge_grades)
    if (judged && nw > 1 && judge_->HasPartGrades()) {
      for (int32_t i = 0; i != n; ++i) {
        std::vector<double> row = sound_.Row(tab, i);
        double x = Clip(sound_.Predict("reg", row) / 2.0, 0.0, 1.0);
        x = judge_->PartGrade("sound", x, jd.sound[i]);
        double w = judge_->FullWeight();
        if (w > 0) x = (x + w * (1.0 - sound_.Predict("lt2", row))) / (1.0 + w);
        r.sounds[i].score = 2.0 * x;
      }
      for (int32_t k = 0; k != nw; ++k) {
        double &x = r.words[k].score;
        if (IsFinite(x)) x = 10.0 * judge_->PartGrade("word", x / 10.0, jd.word[k]);
      }
    }
    double sc[4];
    for (int j = 0; j != 4; ++j) sc[j] = Clip(sent_reg[j] / 10.0, 0.0, 1.0);
    if (!recal_.empty()) {
      // Mandarin: accuracy and prosody recalibrated with the tone evidence
      std::vector<double> t;
      for (const SyllableScore &sy : r.syllables) {
        if (sy.tone_prob >= 0) t.push_back(sy.tone_prob);
      }
      if (t.empty()) t.push_back(1.0);
      std::vector<double> lt, below;
      for (double x : t) {
        lt.push_back(std::log(Clip(x, 1e-3, 1.0)));
        below.push_back(x < 0.5 ? 1.0 : 0.0);
      }
      double f[7] = {sc[0], sc[1], sc[2], sc[3], SumPairwise(t) / t.size(),
                     SumPairwise(lt) / lt.size(), SumPairwise(below) / below.size()};
      for (const auto &kv : recal_) {
        int j = kv.first == "accuracy" ? 0 : kv.first == "fluency" ? 1
              : kv.first == "prosodic" ? 2 : 3;
        double z = 0.0;
        for (int q = 0; q != 7; ++q) z += kv.second[q + 1] * f[q];
        sc[j] = Clip((kv.second[0] + z - 1) / 4, 0.0, 1.0);
      }
    }
    if (judged) {
      static const char *kKinds[4] = {"accuracy", "fluency", "prosodic", "total"};
      for (int j = 0; j != 4; ++j) sc[j] = judge_->Grade(kKinds[j], sc[j], jd);
      if (IsFinite(learner_u) && nw > 1) {
        // accent and the average sound of rated learners (scorer.py, learner_step)
        double sum = 0.0;
        for (int32_t i = 0; i != n; ++i) {
          double p = Sigmoid(BlendLogit(s_zl[i], Minimum(s_zs[i], s_zl[i]), 0.5));
          p = Clip(judge_->Mix(p, jd.sound[i] - judge_->SoundShift()), 1e-4, 1 - 1e-4);
          sum += std::log(p / (1 - p));
        }
        // both fall with the length of the prompt alone (nativeness.py SHORT_U)
        const double brief = std::max(0.0, 1.0 / std::max(n, 5) - 1.0 / 60);
        double z = (sum / n - lrn_step_[2]) / lrn_step_[3] + 29.2 * brief;
        sc[3] = Clip(sc[3] + lrn_step_[0] * Clip(learner_u + 29.6 * brief, -30.0, 1.0) / 8 +
                         lrn_step_[1] * Clip(z, -6.0, 1.0),
                     0.0, 1.0);
      }
    }
    r.accuracy = sc[0];
    r.fluency = sc[1];
    r.prosodic = sc[2];
    r.total = sc[3];
  }
  if (judged && lang_ == "zh") {
    // tones and characters (the word's probability above has its tone already)
    for (WordScore &w : r.words) {
      double lowest = kInf;
      for (int32_t si = w.first_syllable; si != w.first_syllable + w.num_syllables; ++si) {
        SyllableScore &sy = r.syllables[si];
        int32_t v = sy.first_sound, e = sy.first_sound + sy.num_sounds;
        while (v != e && !target.sounds[v].nucleus) ++v;
        if (v == e) continue;
        if (sy.tone_prob >= 0) {
          lowest = std::min(lowest, jd.tone[v]);
          // one syllable is one word for each tone
          if (r.syllables.size() == 1) w.prob = std::min(w.prob, judge_->Mix(sy.tone_prob, jd.tone[v]));
          sy.tone_prob = judge_->Mix(sy.tone_prob, jd.tone[v] - judge_->ToneShift());
        }
        if (sy.prob >= 0) {
          sy.prob = judge_->Mix(sy.prob, Judge::Character(jd.tone[v], &jd.sound[sy.first_sound],
                                                          sy.num_sounds));
        }
      }
      if (IsFinite(lowest) && w.tone_prob >= 0) {
        w.tone_prob = judge_->Mix(w.tone_prob, lowest - judge_->ToneShift());
      }
    }
  }
  r.parts.judged = judged;
  r.parts.not_heard = not_heard;
  r.parts.heads = LowerBy(Sigmoid(BlendLogit(sent_zl, Minimum(sent_zs, sent_zl), s)), other_sentence);
  if (nw == 1 && grades) {
    if (IsFinite(wscore[0])) r.parts.word_score = Clip(wscore[0], 0.0, 10.0);
    r.parts.accuracy = r.accuracy;
    r.parts.total = r.total;
  }
  if (nw > 1 && lang_ != "en") {
    for (const WordScore &w : r.words) r.parts.word_scores.push_back(w.score);
  }
  return r;
  };
  Pass out;
  out.half = assemble(kDecideAt);
  double at = ClipStrictness(strictness);
  out.result = at == kDecideAt ? out.half : assemble(at);
  double t2 = NowMs();
  out.result.ms_align = t1 - t0;
  out.result.ms_score = t2 - t1;
  return out;
}

void PronunciationScorer::Impl::Settle(const Target &target, const std::vector<double> &half,
                                       PronunciationResult *result) const {
  PronunciationResult &r = *result;
  int32_t n_omitted = 0;
  for (WordScore &w : r.words) {
    if (!w.omitted) continue;
    w.prob = std::min(w.prob, kOmittedMax);  // a word that was not said cannot pass
    ++n_omitted;
  }
  Sentence(target, std::min(half.at(0), n_omitted ? kOmittedMax : 1.0), &r);
  int32_t nw = static_cast<int32_t>(r.words.size());
  for (size_t k = 0; k < r.parts.word_scores.size(); ++k) {
    // outside English the grade does not read tone and stress: a word that
    // fails for them would keep a grade near the top
    double x = r.parts.word_scores[k];
    if (x >= 0.0 && half[k] < 0.5) {
      x = std::min(x, kLoneScoreFloor + (10.0 - kLoneScoreFloor) * half[k] / 0.5);
    }
    r.words[k].score = x;
  }
  r.completeness = nw ? 1.0 - static_cast<double>(n_omitted) / nw : 0.0;
  if (r.parts.not_heard) {
    // noise or silence instead of the text: the calibrators were fitted on
    // recordings in which somebody read the text and return mid-range values
    // here. Every level gets the floor probability, every word is omitted.
    const double lo = 1e-4;
    r.prob = lo;
    r.completeness = 0.0;
    for (double *v : {&r.accuracy, &r.fluency, &r.prosodic, &r.total}) {
      if (*v >= 0.0) *v = 0.0;
    }
    for (auto &w : r.words) {
      w.prob = lo;
      w.sounds_prob = lo;
      w.present_prob = 0.0;
      w.omitted = true;
      if (w.score >= 0.0) w.score = 0.0;
    }
    for (auto &sd : r.sounds) {
      sd.prob = sd.prob_lenient = sd.prob_strict = lo;
      if (sd.score >= 0.0) sd.score = 0.0;
    }
    for (auto &sy : r.syllables) {
      if (sy.prob >= 0.0) sy.prob = lo;
      if (sy.tone_prob >= 0.0) sy.tone_prob = lo;
    }
  }
  // a word that was not said has no length to judge, no grade, and no sound or
  // tone above its own probability
  for (auto &w : r.words) {
    if (!w.omitted) continue;
    if (w.score >= 0.0) w.score = 0.0;
    w.length_prob = -1.0;
    w.sounds_prob = std::min(w.sounds_prob, w.prob);
    if (w.stress_prob >= 0.0) w.stress_prob = std::min(w.stress_prob, w.prob);
    if (w.tone_prob >= 0.0) w.tone_prob = std::min(w.tone_prob, w.prob);
    for (int32_t i = w.first_sound; i != w.first_sound + w.num_sounds; ++i) {
      SoundScore &p = r.sounds[i];
      p.length_prob = -1.0;
      p.prob = std::min(p.prob, w.prob);
      if (p.score >= 0.0) p.score = 0.0;
    }
    for (int32_t i = w.first_syllable; i != w.first_syllable + w.num_syllables; ++i) {
      SyllableScore &sy = r.syllables[i];
      if (sy.prob >= 0.0) sy.prob = std::min(sy.prob, w.prob);
      if (sy.tone_prob >= 0.0) sy.tone_prob = std::min(sy.tone_prob, w.prob);
      if (sy.stress_prob >= 0.0) sy.stress_prob = std::min(sy.stress_prob, w.prob);
    }
  }
}

// The heard tone is the first network's alone, the probability that of both:
// where the tone passes, it is the one asked for.
static void HeardTones(const Target &target, PronunciationResult *r) {
  for (size_t i = 0; i < r->syllables.size() && i < target.syllables.size(); ++i) {
    SyllableScore &y = r->syllables[i];
    const TargetSyllable &t = target.syllables[i];
    if (y.tone_heard > 0 && y.tone_prob >= 0.5 && y.tone_heard != t.tone &&
        std::find(t.tone_alts.begin(), t.tone_alts.end(), y.tone_heard) == t.tone_alts.end()) {
      y.tone_heard = t.tone;
    }
  }
}

void PronunciationScorer::Impl::Sentence(const Target &target, double lone_prob,
                                         PronunciationResult *result) const {
  PronunciationResult &r = *result;
  const PronunciationResult::Parts &had = r.parts;
  int32_t nw = static_cast<int32_t>(r.words.size());
  r.prob = had.heads;
  if (nw == 1) {
    // One word: the sentence is that word. The sentence heads were trained on
    // sentences and do not read the word result. Accuracy may only be lowered,
    // to the word's 0-10 accuracy; total moves with it (scorer.py _one_word).
    r.prob = r.words[0].prob;
    if (had.word_score >= 0.0) {
      // A failed lone word: its 0-10 score is capped towards the raters'
      // wrong-word level (scorer.py LONE_SCORE_FLOOR).
      double x = had.word_score;
      if (lone_prob < 0.5) {  // the grades do not move with the strictness
        x = std::min(x, kLoneScoreFloor + (10.0 - kLoneScoreFloor) * lone_prob / 0.5);
      }
      r.words[0].score = x;
      r.accuracy = had.accuracy;
      r.total = had.total;
      double acc = Clip(x / 10.0, 0.0, 1.0);
      if (r.accuracy >= 0.0 && acc < r.accuracy) {
        if (r.total >= 0.0) r.total = Clip(r.total + acc - r.accuracy, 0.0, 1.0);
        r.accuracy = acc;
      }
    }
  } else if (nw > 1 && had.judged) {
    // The log-odds of the sentence heads and of the average sound, added
    // (judge.py sentence).
    double sum = 0.0;
    for (const auto &sd : r.sounds) sum += sd.prob;
    int32_t parts = static_cast<int32_t>(r.sounds.size());
    for (const auto &sy : r.syllables) {
      if (sy.tone_prob <= 0.0 || sy.tone_prob >= 1.0) continue;
      // Mandarin: the tones count as sounds, without the strictness taken off above
      const double t = sy.tone_prob;
      sum += judge_->Mix(t, std::log(t / (1 - t)), judge_->ToneShift());
      ++parts;
    }
    r.prob = judge_->Sentence(r.prob, sum / parts);
  }
  bool unsaid = !had.judged;  // a word that was not said, for the second network
  for (const auto &w : r.words) unsaid = unsaid || w.omitted || w.prob < kNotSaid;
  if (nw > 1 && unsaid && ShortPrompt(target)) {
    // A short phrase: the probability may not exceed the geometric mean of the
    // word probabilities (scorer.py _short_phrase).
    double sum = 0.0;
    for (const auto &w : r.words) sum += std::log(std::max(w.prob, 1e-4));
    r.prob = std::min(r.prob, std::exp(sum / nw));
  }
}

}  // namespace pronunciada
