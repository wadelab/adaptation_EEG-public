# Linking The EEG And Appearance Results After Contrast Adaptation

## Question

How can the current EEG results be reconciled with the psychophysical finding that adaptation changes apparent contrast in a roughly linear, contrast-dependent way?

The main empirical tension is:

- in the appearance-matching data, strong adaptation makes high-contrast probes look weaker, while the weakest probes may even look slightly stronger;
- in the EEG, adaptation changes both the raw `2F` amplitude and the `2F` SNR, with the two measures moving in a broadly similar direction.

So the problem is not that the EEG shows "nothing". It does show a real effect. The issue is that the behavioral effect looks like a contrast-dependent bias in appearance, whereas the EEG looks more like a change in early response strength plus response cleanliness.

## Current Repo Pattern

Very briefly, the current analyses point to the following:

- the EEG probe analysis shows post-adaptation changes in both raw `2F` amplitude and `2F` SNR;
- the SNR view is especially informative because it makes clear that part of the effect involves the local broadband baseline around the tagged frequency, not just the tagged bin itself;
- the appearance-matching data show a contrast-dependent crossover, with stronger probes shifting downward in apparent contrast and the weakest probes tending to shift upward or at least not downward.

That means the EEG and psychophysics are not simply redundant measurements of the same scalar quantity.

## Extra Constraints That Should Be Built In

I think any useful linking model should now explicitly include four additional observations.

### 1. V1 is a population of sigmoidal transducers

At the first stage, each neuron can be treated as a sigmoidal contrast transducer with a semi-saturation constant `c50`, for example:

`r_i(c) = g_i * c^n / (c^n + c50_i^n)`

The key population fact is that the `c50` values are not flatly distributed. Most neurons are concentrated at relatively low `c50`, around roughly `0.1`, with a thinner tail extending to larger `c50` values.

That matters because:

- low-to-mid contrasts recruit a large fraction of the population;
- many neurons are already near saturation by high probe contrasts;
- only a minority of higher-`c50` neurons remain strongly informative at the top end of the contrast range.

### 2. The EEG effect is not only SNR

The EEG effect should not be described as "just an SNR effect". We also see a real change in raw `2F` amplitude, and it broadly tracks the SNR change.

That implies adaptation is not merely changing how we normalize the response. It is changing the early phase-locked response itself as well.

### 3. Very small SSVEP responses are hard to measure

At the low end of the contrast range, genuinely small phase-locked responses are difficult to estimate cleanly with SSVEP.

So even if the underlying neural code changes at low probe contrasts, the measured `2F` amplitude may be partly floor-limited and therefore less diagnostic than the underlying sensory representation.

### 4. The observed SSVEP contains signal plus baseline

The measured SSVEP amplitude is not a pure readout of the phase-locked sensory response.

Conceptually, the `2F` bin contains:

- a **phase-locked response component**, which is the part we care about as a sensory signal;
- and a **broadband baseline component**, which occupies the same spectral neighborhood and contributes to the measured bin amplitude.

The sidebands are useful because they give an estimate of that local baseline.

## Why The Series et al. Idea Is Helpful

The useful move in Series, Stocker, and Simoncelli (2009) is to separate:

- an **encoding stage**, which adapts, and
- a **decoding/readout stage**, which may remain partly or wholly fixed.

Their central point is that adaptation can improve local coding efficiency or change neural reliability while still producing perceptual bias if the downstream readout is "unaware" of the new code. In other words:

- changes in **precision / Fisher information / SNR**, and
- changes in **appearance / bias**

do not have to move together.

That distinction seems exactly right for the present problem.

## A More Concrete Two-Stage Model

I think the cleanest account is still a **two-stage contrast code with partial decoder mismatch**, but it should now be stated more concretely.

### Stage 1: adapted V1 encoder

Assume contrast is encoded by a population of V1 neurons with Naka-Rushton-like transducers and a `c50` distribution concentrated near `0.1`.

Before adaptation:

- low and moderate contrasts are represented strongly because many low-`c50` neurons are already on the steep part of their transducer;
- high contrasts are represented by a mixture of a large low-`c50` pool that is already saturating and a smaller high-`c50` tail that still carries dynamic range.

After adaptation to a strong adaptor such as `0.8`, the first stage changes in at least three ways:

1. **Gain reduction / response compression**
   The neurons most strongly driven by the adaptor are suppressed the most. In this population, that likely includes many of the low-`c50` neurons that dominate the code at low and moderate contrasts and are already close to saturation at high contrasts.

2. **Noise reduction**
   Broadband noise, shared variability, or untuned fluctuations decrease. This is the part most naturally captured by the SNR analysis.

3. **Redistribution of relative evidence across the population**
   The adapted code becomes less dominated by the heavily adapted low-`c50` pool and relatively more influenced by the higher-`c50` tail. In effect, adaptation changes not only overall gain but also which part of the population carries the most diagnostic evidence.

So stage 1 does not have to behave like a single gain knob. It can simultaneously:

- reduce the contribution of heavily driven neurons,
- clean up the response by lowering broadband noise,
- and reshape the contrast code across the `c50` population.

## EEG Measurement Model

The EEG is probably not reading out "perceived contrast" directly. It is more plausibly measuring a pooled property of the early code such as:

- pooled phase-locked modulation,
- response coherence,
- slope mass,
- or reliability-weighted population response.

But the important extra point is that the measured SSVEP amplitude is itself a composite observation.

Conceptually:

- the latent sensory signal is the **phase-locked population response** at `2F`;
- the measured FFT amplitude at `2F` is that phase-locked signal sitting on top of a **broadband baseline**;
- the sidebands estimate the local broadband baseline;
- SNR therefore tells us about the phase-locked signal relative to that baseline.

This helps organize the EEG findings:

- because raw `2F` amplitude changes as well as SNR, adaptation is probably changing the phase-locked response itself;
- because SNR changes are especially clear, adaptation is probably also changing the local baseline or response reliability;
- because tiny phase-locked responses are hard to measure, low-contrast EEG effects can be compressed toward a measurement floor even when the underlying population code has changed.

So the EEG is best thought of as a noisy window onto stage 1, not as a direct perceptual readout.

## Stage 2: fixed or partly fixed decoder

Now assume the downstream readout still interprets the adapted population using something close to the **pre-adaptation labels** of those channels.

This is the key "unaware homunculus" move:

- channel identities are treated as if they still mean what they meant before adaptation;
- the decoder may also retain outdated assumptions about gain and noise;
- the decoder may be only **partly** aware, not fully blind, but it does not fully recalibrate to the adapted code.

This is important because a partially mismatched decoder can convert a cleaned-up but redistributed early code into a perceptual bias.

## How This Could Produce The Behavioral Crossover

### High-contrast probes look weaker

For a strong probe, the adapted encoder under-represents the high-contrast end of the code because the neurons that usually dominate that regime have been suppressed or redistributed. In a population with many low-`c50` neurons, this effect is especially strong because a large part of the pre-adaptation high-contrast code comes from neurons that were already near saturation and then were hit hardest by adaptation.

If the decoder still uses the old labels, it will read that shifted population pattern as coming from a weaker contrast.

So:

- stage 1 can still have decent reliability, and even a clearer response relative to broadband baseline;
- but stage 2 can nevertheless assign the wrong contrast label;
- which produces the drop in apparent contrast for strong probes.

### Low-contrast probes can look stronger

This is the harder part, and it is why a pure global gain model is not enough.

A low-contrast increase becomes plausible if adaptation does two things at once:

1. it suppresses and cleans up the high-response part of the population code;
2. it leaves the low-to-mid contrast evidence relatively cleaner or relatively more diagnostic than before.

Then a weak probe after adaptation can produce a population pattern that is:

- not necessarily much larger in absolute phase-locked amplitude,
- but cleaner,
- and differently weighted across the `c50` population.

An unaware decoder that still interprets that pattern with pre-adaptation labels can then over-read it as a somewhat stronger contrast than the physical input would normally imply.

So the low-contrast "boost" does **not** require a huge low-contrast increase in raw SSVEP amplitude. It can arise from:

- noise reduction,
- redistribution of evidence across low- and high-`c50` neurons,
- and fixed labeled-line decoding.

This is also where the SSVEP measurement floor matters. At the weak end, the true phase-locked signal may be small enough that the measured amplitude is partly pinned to the broadband baseline. That makes it easier for behavior and EEG amplitude to diverge at low contrast even if they are both driven by the same adapted encoder.

## Why EEG And Psychophysics Need Not Match One-To-One

I think the most important conceptual point is this:

**the EEG is closer to the adapted encoder, while the appearance matches are closer to the output of a partially mismatched decoder.**

That can explain why:

- post-adaptation `2F` amplitude changes;
- post-adaptation `2F` SNR also changes, often especially clearly;
- small responses are hard to measure cleanly with SSVEP;
- yet perceived contrast shifts in opposite directions at low and high probe contrasts.

This is very close to the logic of Series et al.:

- adaptation can improve coding efficiency or reliability locally,
- but if the readout remains mismatched, the percept can still be biased.

So the dissociation between EEG and behavior may not be a problem at all. It may be exactly what a two-stage encoder-decoder architecture should produce.

## What Seems Insufficient

Several simpler accounts now look inadequate.

### 1. Pure tagged-amplitude account

If perceived contrast were read out directly from raw `2F` amplitude, the EEG and psychophysics should look much more alike than they do.

### 2. Pure global gain reduction

If adaptation simply scaled the early response down everywhere, then both EEG and appearance should mostly decrease across the whole contrast range. That does not match the observed crossover.

### 3. Pure noise-reduction account with an aware decoder

If adaptation only improved reliability and the decoder fully updated to that new reliability, I would expect clearer effects on discriminability than on appearance bias. The appearance shifts suggest decoder mismatch is still doing important work.

### 4. Pure baseline artifact account

The EEG effect cannot be dismissed as "just baseline" because raw amplitude changes broadly track the SNR changes. That implies adaptation is affecting the phase-locked sensory response as well as the baseline around it.

## My Best Working Model

If I had to summarize the current best hypothesis in one sentence, it would be:

> Adaptation reshapes a V1 contrast code built from sigmoidal neurons with mostly low `c50` values, changing both the phase-locked signal and its reliability, and appearance is generated by a downstream readout that still assumes something close to the pre-adaptation codebook.

This gives a natural division of labor:

- **EEG** indexes the adapted first stage through a mixture of phase-locked signal and broadband baseline;
- **appearance matching** indexes the output of a decoder applied to that adapted code;
- the mismatch between those two levels is what generates the apparent contradiction.

## Concrete Modeling Implications

The next useful model should explicitly fit both datasets with different observation models from the same latent encoder.

### Shared latent encoder

Use a population of contrast channels with:

- Naka-Rushton CRFs,
- a realistic `c50` distribution concentrated near `0.1`,
- adaptor-dependent gain reduction,
- optional shifts in effective sensitivity or `c50`,
- and a noise term that can decrease after adaptation.

### EEG observation model

Map the latent encoder to EEG using:

- pooled phase-locked modulation energy,
- pooled slope mass,
- or a reliability-weighted population response,
- plus an explicit broadband baseline term at the measurement stage.

That observation model should be allowed to capture:

- a true change in the phase-locked response,
- a change in the local broadband baseline,
- and the fact that tiny phase-locked responses are hard to estimate once they approach the baseline floor.

### Perceptual observation model

Map the same encoder to behavior using:

- an ML or posterior-mean decoder,
- with an **awareness parameter** that controls how much the decoder updates to the adapted encoder.

The main free parameter is therefore not just adaptation strength, but also decoder awareness.

## Predictions Of This Account

If this story is right, several things should follow.

### 1. EEG should align better with encoder precision than with appearance bias

The EEG changes should predict:

- lower sideband noise,
- larger SNR,
- and a similar-direction change in raw `2F` amplitude,

more strongly than they predict direct appearance bias.

### 2. Bias should depend on decoder awareness

If the decoder becomes more aware over time or with training, then:

- the appearance bias should shrink,
- but the early EEG signature of adaptation could remain.

### 3. Low-contrast behavioral effects need not have large low-contrast EEG amplitude effects

A low-contrast perceptual increase can coexist with:

- only a small increase in raw tagged amplitude, or even
- no obvious measurable increase in raw amplitude,

provided the code becomes cleaner, the low-end signal is near measurement floor, and the readout remains mismatched.

### 4. A single-stage fit should struggle

Any model that tries to explain both datasets using only a monotonic mapping from EEG amplitude to perceived contrast should fail or require implausible parameter choices.

## Bottom Line

I do think there is a coherent model linking the two observations, and it is very much in the spirit of the Series et al. "Homunculus" paper.

The most plausible version is:

- adaptation changes the first-stage V1 contrast code;
- that code is built from sigmoidal transducers with a `c50` distribution concentrated near `0.1`;
- the EEG reflects both the phase-locked response of that stage and the broadband baseline under it;
- adaptation changes both the phase-locked signal and its reliability;
- appearance is generated by a second readout stage that still assumes something close to the old labeled-line code.

Under that account, the fact that the psychophysics looks contrast-dependent and sign-changing, while the EEG shows related amplitude and SNR changes, is not a contradiction. It is close to the expected signature of:

- an **adapted encoder**,
- measured through a noisy SSVEP observation model,
- and read out by an **unaware or only partly aware decoder**.

## Practical Next Step

The existing `modeling/series_contrast_adaptation_model.py` is already close to this logic. The next step should be to make the split explicit:

1. fit the latent encoder to the EEG with both a phase-locked term and a broadband baseline term;
2. decode behavior from the same encoder with a decoder-awareness parameter;
3. ask whether the same latent adaptation state can produce:
   - the measured amplitude change,
   - the measured SNR change,
   - and the low-to-high contrast crossover in appearance matches.

That feels like the right formal test of whether the "unaware homunculus" idea is actually doing the work here.
