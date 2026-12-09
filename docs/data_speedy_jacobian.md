# R2 Jacobian-sample files: what the variables mean

Files: `run/speedy-jacobian/jacobian_T31L8-aqua_yNNNN.nc`, one per nature-run year 11–40, written by
`drivers/speedy_jacobian_samples.jl` (design in `docs/technical.md` §7.3). QC summary file:
`jacobian-qc_T31L8-aqua_y0011-0040.nc`, from `drivers/speedy_jacobian_qc.jl` (last section below).

## What one "state" is

Every 4 days of the nature run (91 per year) we take the atmospheric state **x** and ask how the
**6 h map M** responds to small changes of x. M(x) is "run SpeedyWeather for 6 h from x"; its Jacobian
**M′ = ∂M/∂x** is a huge matrix (about 10⁴ × 10⁴) that we never form. We store only products of it with a
few directions:

- **JVP (forward, tangent-linear), M′v:** how the state 6 h later changes when x is nudged along v.
  Computed by finite differences: [M(x + εv) − M(x − εv)] / 2ε.
- **VJP (reverse, adjoint), M′ᵀw:** which change of x now would most change the projection of the
  6 h state onto w. Computed exactly by Reactant/Enzyme reverse-mode AD.

These are the training targets for the derivative loss of the emulator (stage B of R4): the emulator
must not only predict M(x), but also reproduce M′v and M′ᵀw.

## The state vector and its storage

The model state is spectral: each field is a set of complex spherical-harmonic coefficients, indexed by
degree l and order m (0 ≤ m ≤ l; the range of l is in the `l` variable), on 8 σ layers (except lnps, which is a surface field).
Every field-valued variable is stored as two real arrays, `_re` and `_im`.

| field | meaning | units |
|---|---|---|
| `vor` | relative vorticity | s⁻¹ |
| `div` | horizontal divergence | s⁻¹ |
| `T` | temperature | K |
| `q` | specific humidity | kg kg⁻¹ |
| `lnps` | natural log of surface pressure (SpeedyWeather's convention) | 1 |

## Dimensions

| dimension | size | meaning |
|---|---|---|
| `coef` | spectral coefficients | one per (l, m) pair; see `l` and `m` |
| `layer` | 8 | σ layer, 1 = top (σ ≈ 0.017), 8 = bottom |
| `state` | 91 | sample times in this year, every 4 days |
| `vdir` | 4 | tangent directions v₁…v₄ (1–2 grown, 3–4 random) |
| `wdir` | 4 | cotangent directions w₁…w₄ (all random) |
| `field` | 5 | vor, div, T, q, lnps, in that order |
| `degree` | max(l) + 1 | spherical-harmonic degree l = 0, 1, … (for spectra) |
| `grid` | grid points | the model's Gaussian grid, for roughness only |

## Coordinates

| variable | meaning |
|---|---|
| `l`, `m` (coef) | degree and order of each spectral coefficient (0-based) |
| `sigma` (layer) | σ = p/pₛ at each layer |
| `time` (state) | model time of x, hours since 0001-01-01, no-leap calendar |
| `time_index` (state) | the snapshot number of x in that year's nature file |

## The state and the map, per field `<f>` ∈ {vor, div, T, q, lnps}

| variable | dims | meaning |
|---|---|---|
| `x_<f>_re/_im` | coef, [layer], state | the state x, read from the nature run |
| `Mx_<f>_re/_im` | coef, [layer], state | M(x): the state 6 h later, recomputed here |
| `momentum_roughness` | grid, state | surface roughness length z₀ (m) carried with x; a fixed input to M, not differentiated |

## Directions and derivative products, per field

| variable | dims | meaning |
|---|---|---|
| `v_<f>_re/_im` | coef, [layer], vdir, state | perturbation direction v (a small change of x) |
| `Mv_<f>_re/_im` | coef, [layer], vdir, state | **JVP M′v**: the change of the 6 h state per unit change of x along v |
| `w_<f>_re/_im` | coef, [layer], wdir, state | cotangent direction w (a weighting of the 6 h state) |
| `MTw_<f>_re/_im` | coef, [layer], wdir, state | **VJP M′ᵀw**: the gradient with respect to x of w·M(x) |

**Two kinds of v (`v_kind`):**
1. **Grown (v₁, v₂):** a 4-member ensemble starts 2 days before x from tiny random perturbations. By time x
   the member differences have rotated into the fastest-growing directions. These are the directions that
   actually matter for forecast error.
2. **Random (v₃, v₄):** random spectral noise with the climatological spectrum of each field.

The w are random, with the climatological spectrum.

**Normalisation (σ-RMS).** Each v and w is multiplied by one scalar (`v_scale`, `w_scale`) so that its
size in "climatological standard deviations" is 1:

  σ-RMS(d) = sqrt( Σ_f ‖d_f‖² / σ_f²  /  Σ_f N_f ),

with σ_f the climatological RMS anomaly of field f (`sigma_clim`) and N_f its number of stored
coefficients. A unit-σ-RMS v is a "typical-sized anomaly"; the finite-difference step is ε = 10⁻⁸ of that.
The ratios between fields within a direction are kept, so v is still physically meaningful. Because M′ is
linear, M′v carries the same scale as v.

**Units of w and M′ᵀw.** The netCDF says "1". In practice w is stored in the same numerical units as the
state, and the pairing w·d is the plain sum over all fields and coefficients of Re(conj(w)·d), with no
σ weighting. With that same pairing, M′ᵀw has the same numerical units as x.

## Diagnostics

| variable | dims | meaning |
|---|---|---|
| `tl` | vdir, wdir, state | wⱼ · (M′vᵢ): every w paired with every finite-difference JVP |
| `adj` | vdir, wdir, state | (M′ᵀwⱼ) · vᵢ: every Reactant VJP paired with every v |
| `lin_hi` | vdir, state | σ-RMS of [M′v(10ε) − M′v(ε)] / σ-RMS of M′v(ε); every 10th state, NaN elsewhere |
| `lin_lo` | vdir, state | the same with ε/10 |
| `nature_consistency` | state | σ-RMS of [M(x) − (next nature snapshot)] / σ-RMS of [M(x) − x]: how well the recomputed map reproduces the stored trajectory (Float32 storage error, ≈ 2e-5) |
| `t_state` | state | wall time per state (s) |
| `sigma_clim` | field | σ_f, climatological RMS anomaly of each field (all coefficients and layers) |
| `clim_var_l_<f>` | degree, [layer] | climatological anomaly variance per coefficient at each degree l: the spectrum used to draw random v and w |

## What the checks mean

**Dot-product test (`tl` vs `adj`).** For any v and w, w · (M′v) = (M′ᵀw) · v exactly; that identity is
what "adjoint" means. Here the left side comes from finite differences of the forward model and the right
side from reverse-mode AD: two completely independent calculations. If they agree for all 16 (v, w) pairs,
both are correct. The summary measure is max |tl − adj| / rms(tl) over the 4 × 4 pairs.

**Linearity test (`lin_hi`, `lin_lo`).** This checks the finite-difference JVP alone: is ε small enough that
the difference quotient is the derivative, not a secant across a nonlinearity (10ε should agree with ε),
and large enough to beat roundoff (ε/10 is noisier, ≈ 1e-4, which is expected)?

**Why some states fail.** SpeedyWeather's physics has on/off switches (convection triggers, condensation
at saturation, the PBL scheme). M is continuous but has kinks. If x sits within ε of a switch, the
finite-difference secant straddles it, while the AD gives the derivative of the branch x is on. Both are
"right", but M′ is not defined there, so the two disagree and the linearity test fails. Those states are
poor training targets for a smooth emulator, so they get flagged.

## QC file `jacobian-qc_T31L8-aqua_y0011-0040.nc` (all years, 2730 states)

| variable | dims | meaning |
|---|---|---|
| `year`, `state_index` | state | where the state is: nature year, and index in that year's jacobian file |
| `time`, `time_index` | state | as above |
| `dot` | state | dot-test measure max |tl − adj| / rms(tl) |
| `dot_v` | vdir, state | the same, maximised over w only, per v, to see whether grown or random v fail |
| `lin_hi`, `lin_lo`, `nature_consistency` | | copied from the year files |
| `v_kind` | vdir | 1 grown, 2 random |
| `ok` | state | 1 if `dot` < 1e-4 (the `qc_threshold` attribute): usable JVP targets |
