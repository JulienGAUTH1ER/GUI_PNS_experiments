"""Choix automatique des rise times pour déterminer la droite de PNS.

Logique pure (aucune dépendance GUI), pilotée acquisition par acquisition :

    planner = AutoRiseTimePlanner(is_forbidden=...)
    while (tau := planner.next_tau()) is not None:
        ...  # acquisition complète à ce tau
        planner.record(tau, threshold_or_None)

Stratégie
---------
1. Phase initiale : on teste 150 us et 400 us (si l'un est dans une zone
   interdite, on prend le rise time autorisé le plus proche).
2. Phase de recherche : un rise time « sans seuil » (aucune stimulation sur
   toute la plage de gradients [0, Gmax(tau)]) est remplacé par un rise time
   décalé de 50 us, dans le sens qui rend le seuil plus atteignable. Gmax
   croît avec tau jusqu'à tau_sat (limite de gradient) puis reste plat alors
   que le seuil continue de monter : le meilleur rapport Gmax/seuil est donc
   à tau_sat, et on se déplace toujours vers lui. Si le rise time visé est
   interdit, on prend l'autorisé le plus proche.
3. Phase de dichotomie : une fois deux seuils connus, on coupe en deux le plus
   grand intervalle entre rise times ayant un seuil, jusqu'à atteindre le
   nombre maximal de rise times ou ne plus avoir d'intervalle assez large.

La droite de PNS est G_seuil = a + b * tau (moindres carrés sur les seuils).
"""

from .hardware import MAX_GRADIENT_MT_PER_M, MAX_SLEW_RATE_MT_PER_M_PER_MS

# Rise times de départ (us).
DEFAULT_START_TAUS_US = (150, 400)
# Pas de la recherche quand aucune stimulation n'est obtenue (us).
SEARCH_STEP_US = 50
# Grille des rise times (raster du gradient, cf. TAU_STEP_US de la GUI).
TAU_GRID_US = 10
# Bornes de recherche (us).
MIN_TAU_US = 10
MAX_TAU_US = 1000
# Nombre maximal de rise times testés (recherche + dichotomie).
DEFAULT_MAX_RISE_TIMES = 5
# Un intervalle plus étroit que cette valeur (us) n'est plus coupé.
DEFAULT_MIN_GAP_US = 2 * TAU_GRID_US

# Rise time à partir duquel le gradient maximal atteignable sature (us).
TAU_SATURATION_US = MAX_GRADIENT_MT_PER_M / MAX_SLEW_RATE_MT_PER_M_PER_MS * 1000.0


def fit_line(points):
    """Moindres carrés G = a + b * tau sur une liste de (tau_us, seuil).

    Renvoie (a, b), ou None avec moins de deux rise times distincts.
    """
    pts = [(float(t), float(g)) for t, g in points]
    if len({t for t, _ in pts}) < 2:
        return None
    n = len(pts)
    mean_t = sum(t for t, _ in pts) / n
    mean_g = sum(g for _, g in pts) / n
    var_t = sum((t - mean_t) ** 2 for t, _ in pts)
    b = sum((t - mean_t) * (g - mean_g) for t, g in pts) / var_t
    return mean_g - b * mean_t, b


def rheobase_chronaxie(a, b):
    """Rhéobase et chronaxie de la droite G = a + b * tau (tau en us, G en mT/m).

    Loi de Weiss / Lapicque : G_seuil = G_rheo * (1 + tau / c), avec
        rhéobase  G_rheo = a        (mT/m, seuil extrapolé à tau = 0)
        chronaxie c      = a / b    (us, tau pour lequel G_seuil = 2 * G_rheo)
    Renvoie (rhéobase en mT/m, chronaxie en us), ou None si a ou b est nul.
    Avec des données bruitées, la droite peut avoir une pente (ou une
    ordonnée) négative : la chronaxie est alors négative (non physiologique)
    mais l'équation reste exacte.
    """
    if a == 0 or b == 0:
        return None
    return a, a / b


def format_line_equation(a, b):
    """Équation de la droite de PNS sous la forme G = G_rheo·(1 + τ/c), avec
    G_rheo (mT/m) et c (µs) remplacés par leurs valeurs
    (repli sur G = a + b * tau si a ou b est nul)."""
    rc = rheobase_chronaxie(a, b)
    if rc is None:
        return f"G = {a:.1f} + {b:.3f}\u00b7\u03c4"
    rheobase, chronaxie = rc
    sign = "+" if chronaxie > 0 else "\u2212"
    return f"G = {rheobase:.1f}\u00b7(1 {sign} \u03c4/{abs(chronaxie):.0f})"


class AutoRiseTimePlanner:
    """Décide, rise time après rise time, quel tau tester ensuite."""

    def __init__(self, is_forbidden=None, start_taus=DEFAULT_START_TAUS_US,
                 search_step_us=SEARCH_STEP_US, grid_us=TAU_GRID_US,
                 min_tau_us=MIN_TAU_US, max_tau_us=MAX_TAU_US,
                 max_rise_times=DEFAULT_MAX_RISE_TIMES,
                 min_gap_us=DEFAULT_MIN_GAP_US,
                 tau_saturation_us=TAU_SATURATION_US):
        self.is_forbidden = is_forbidden or (lambda tau: False)
        self.search_step_us = search_step_us
        self.grid_us = grid_us
        self.min_tau_us = min_tau_us
        self.max_tau_us = max_tau_us
        self.max_rise_times = max_rise_times
        self.min_gap_us = min_gap_us
        self.tau_saturation_us = tau_saturation_us

        # tau -> seuil (mT/m), ou None si aucune stimulation sur la plage.
        self.results = {}
        self.order = []            # rise times dans l'ordre de test
        self.finish_reason = None  # renseigné quand next_tau() renvoie None

        # Phase initiale : rise times de départ, ramenés sur des taus autorisés.
        self._pending_start = []
        for tau in start_taus:
            resolved = self._nearest_allowed(tau)
            if resolved is not None and resolved not in self._pending_start:
                self._pending_start.append(resolved)
        self._anchors = list(self._pending_start)

        # Phase de recherche : une chaîne par ancre sans seuil.
        # ancre -> {"pos": dernier tau testé, "dir": +1/-1, "done": bool}
        self._chains = {}
        # Phase de dichotomie : intervalles (lo, hi) qu'on ne coupe plus.
        self._exhausted_gaps = set()
        self._current_gap = None

    # ------------------------------------------------------------------
    # Accès
    # ------------------------------------------------------------------

    @property
    def thresholds(self):
        """[(tau, seuil)] triés par tau, pour les rise times avec seuil."""
        return sorted((t, g) for t, g in self.results.items() if g is not None)

    @property
    def line(self):
        """(a, b) de la droite G = a + b * tau, ou None (< 2 seuils)."""
        return fit_line(self.thresholds)

    @property
    def is_finished(self):
        return self.finish_reason is not None

    # ------------------------------------------------------------------
    # Utilitaires
    # ------------------------------------------------------------------

    def _snap(self, tau):
        return int(tau / self.grid_us + 0.5) * self.grid_us

    def _allowed(self, tau):
        return (self.min_tau_us <= tau <= self.max_tau_us
                and not self.is_forbidden(tau))

    def _nearest_allowed(self, target, lo=None, hi=None, prefer=0,
                         exclude_tested=False):
        """Rise time autorisé le plus proche de `target` (grille de grid_us),
        optionnellement strictement dans ]lo, hi[ et non déjà testé.
        En cas d'égalité, `prefer` (+1/-1) départage ; 0 -> le plus petit."""
        target = self._snap(target)
        max_offset = int((self.max_tau_us - self.min_tau_us) / self.grid_us) + 1
        for k in range(max_offset + 1):
            offsets = (0,) if k == 0 else (
                (prefer, -prefer) if prefer else (-1, 1))
            for sign in offsets:
                tau = target + sign * k * self.grid_us
                if lo is not None and tau <= lo:
                    continue
                if hi is not None and tau >= hi:
                    continue
                if exclude_tested and tau in self.results:
                    continue
                if self._allowed(tau):
                    return tau
        return None

    # ------------------------------------------------------------------
    # Enregistrement d'un résultat
    # ------------------------------------------------------------------

    def record(self, tau, threshold):
        """Enregistre le résultat d'une acquisition à `tau`.

        threshold : seuil estimé (mT/m) s'il y a eu au moins une stimulation
        sur la plage testée, None sinon.
        """
        if tau not in self.results:
            self.order.append(tau)
        self.results[tau] = threshold

        if tau in self._anchors and threshold is None:
            self._chains[tau] = {
                "pos": tau,
                "dir": 1 if tau < self.tau_saturation_us else -1,
                "done": False,
            }
        # Un tau issu d'une chaîne de recherche : la chaîne avance ou s'arrête.
        for chain in self._chains.values():
            if chain.get("last") == tau:
                chain["pos"] = tau
                if threshold is not None:
                    chain["done"] = True
                elif (chain["dir"] > 0 and tau >= self.tau_saturation_us):
                    # on a dépassé tau_sat : plus de meilleur candidat de ce côté
                    chain["done"] = True
        # Un essai de dichotomie sans seuil : on n'insiste pas sur l'intervalle.
        if self._current_gap is not None:
            lo, hi = self._current_gap
            if threshold is None and lo < tau < hi:
                self._exhausted_gaps.add((lo, hi))
            self._current_gap = None

    # ------------------------------------------------------------------
    # Choix du prochain rise time
    # ------------------------------------------------------------------

    def next_tau(self):
        """Prochain rise time à tester, ou None si c'est terminé
        (la raison est alors dans `finish_reason`)."""
        # 1. rise times de départ
        for tau in self._pending_start:
            if tau not in self.results:
                return tau

        # 2. recherche autour des rise times sans stimulation
        for anchor in self._anchors:
            chain = self._chains.get(anchor)
            if chain is None or chain["done"]:
                continue
            tau = self._next_search_tau(chain)
            if tau is None:
                chain["done"] = True
                continue
            chain["last"] = tau
            return tau

        # 3. dichotomie
        if len(self.thresholds) < 2:
            self.finish_reason = (
                "no_threshold" if not self.thresholds
                else "single_threshold")
            return None
        if len(self.results) >= self.max_rise_times:
            self.finish_reason = "max_rise_times"
            return None
        tau = self._next_dichotomy_tau()
        if tau is None:
            self.finish_reason = "gaps_too_narrow"
            return None
        return tau

    def _next_search_tau(self, chain):
        """Rise time suivant d'une chaîne de recherche (pas de 50 us vers
        tau_sat), ou None si elle est épuisée."""
        direction = chain["dir"]
        candidate = chain["pos"] + direction * self.search_step_us
        if candidate in self.results:
            return None  # territoire déjà exploré (ex. l'autre ancre)
        if direction < 0 and candidate < self.tau_saturation_us:
            return None  # on repasserait de l'autre côté de tau_sat
        if not (self.min_tau_us <= candidate <= self.max_tau_us):
            return None
        if self._allowed(candidate):
            return candidate
        # Zone interdite : le plus proche autorisé, toujours « devant » pos
        # (sinon on ferait du surplace) et pas encore testé.
        lo = chain["pos"] if direction > 0 else None
        hi = chain["pos"] if direction < 0 else None
        return self._nearest_allowed(
            candidate, lo=lo, hi=hi, prefer=direction, exclude_tested=True)

    def _next_dichotomy_tau(self):
        valid = [t for t, _ in self.thresholds]
        gaps = sorted(
            ((hi - lo, lo, hi) for lo, hi in zip(valid, valid[1:])),
            key=lambda g: (-g[0], g[1]))
        for width, lo, hi in gaps:
            if width < self.min_gap_us or (lo, hi) in self._exhausted_gaps:
                continue
            tau = self._nearest_allowed(
                (lo + hi) / 2, lo=lo, hi=hi, exclude_tested=True)
            if tau is None:
                self._exhausted_gaps.add((lo, hi))
                continue
            self._current_gap = (lo, hi)
            return tau
        return None
