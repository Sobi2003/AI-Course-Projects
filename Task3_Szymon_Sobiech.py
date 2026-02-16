import numpy as np
import matplotlib
matplotlib.use("TkAgg")  # backend okienkowy
import matplotlib.pyplot as plt
from matplotlib.widgets import Button, TextBox, RadioButtons, CheckButtons

# ---------- Aktywacje ----------
def heaviside(s, beta=1.0):
    return (s >= 0).astype(float)

def d_heaviside(s, y=None, beta=1.0):
    # W zadaniu: w treningu perceptronu przyjmujemy f'(s) ≡ 1
    if isinstance(s, np.ndarray):
        return np.ones_like(s, dtype=float)
    return 1.0

def logistic(s, beta=1.0):
    return 1.0 / (1.0 + np.exp(-beta * s))

def d_logistic(s, y=None, beta=1.0):
    if y is None:
        y = logistic(s, beta)
    return beta * y * (1.0 - y)

# Dodatkowe (do EWALUACJI, nie do treningu)
def tanh_act(s, beta=1.0):     return np.tanh(beta * s)
def sin_act(s, beta=1.0):      return np.sin(beta * s)
def sign_act(s, beta=1.0):     return np.sign(s)
def relu(s, beta=1.0):         return np.where(s > 0, s, 0.0)
def lrelu(s, beta=1.0):        return np.where(s > 0, s, 0.01 * s)

ACTIVATIONS = {
    "heaviside": (heaviside, d_heaviside, True),
    "logistic":  (logistic,  d_logistic,  True),
    "tanh":      (tanh_act,  None,        False),
    "sin":       (sin_act,   None,        False),
    "sign":      (sign_act,  None,        False),
    "relu":      (relu,      None,        False),
    "lrelu":     (lrelu,     None,        False),
}

# ---------- Neuron ----------
class SingleNeuron:
    """
    s = w^T x_aug, x_aug = [x1, x2, 1]; y = f(s)
    Uczenie (SGD): Δw = η (d − y) f′(s) x_aug
    """
    def __init__(self, beta=1.0, rng=None):
        self.beta = beta
        self.rng = np.random.default_rng(rng)
        self.w = self.rng.normal(0.0, 0.5, size=3)  # [w1, w2, b]

    def forward_s(self, X: np.ndarray) -> np.ndarray:
        X_aug = np.c_[X, np.ones(len(X))]
        return X_aug @ self.w

    def predict(self, X: np.ndarray, act_name: str = "logistic") -> np.ndarray:
        f, _, _ = ACTIVATIONS[act_name]
        s = self.forward_s(X)
        return f(s, self.beta)

    def decision(self, X: np.ndarray, act_name: str = "logistic", threshold: float = 0.5) -> np.ndarray:
        """
        Zwraca etykiety 0/1. Progi dobrane do zakresu aktywacji:
          - heaviside:       0/1 już po aktywacji (równoważne s>=0)
          - logistic:        próg 0.5
          - tanh, sin, sign: próg 0.0 (zakres [-1,1] lub {-1,0,1})
          - relu, lrelu:     decyzję bierzemy z s>=0 (monotoniczne w s)
        """
        if act_name == "heaviside":
            y = self.predict(X, act_name="heaviside")
            return y.astype(int)
        if act_name == "logistic":
            y = self.predict(X, act_name="logistic")
            return (y >= 0.5).astype(int)
        if act_name in ("tanh", "sin", "sign"):
            y = self.predict(X, act_name=act_name)
            return (y >= 0.0).astype(int)
        if act_name in ("relu", "lrelu"):
            s = self.forward_s(X)
            return (s >= 0.0).astype(int)
        y = self.predict(X, act_name="logistic")
        return (y >= 0.5).astype(int)

    def train_epoch(self, X: np.ndarray, d: np.ndarray, eta: float = 0.2,
                    act_name: str = "logistic", var_eta=None,
                    epoch_idx: int = 0, nmax: int = 1):
        f, df, trainable = ACTIVATIONS[act_name]
        if not trainable:
            raise ValueError(f"Aktywacja '{act_name}' nie wspiera treningu. Użyj 'heaviside' lub 'logistic'.")

        idx = np.arange(len(X))
        self.rng.shuffle(idx)
        X_sh = X[idx]
        d_sh = d[idx]

        for n, (x, di) in enumerate(zip(X_sh, d_sh), start=1):
            # η(n) kosinusowa (opcjonalnie)
            if var_eta is not None and "eta_min" in var_eta and "eta_max" in var_eta:
                eta_n = var_eta["eta_min"] + (var_eta["eta_max"] - var_eta["eta_min"]) * \
                        (1.0 + np.cos((epoch_idx * len(X) + n) / (nmax * len(X)) * np.pi))
            else:
                eta_n = eta

            x_aug = np.array([x[0], x[1], 1.0])
            s = np.dot(self.w, x_aug)
            y = f(s, self.beta)
            der = df(s, y, self.beta)
            eps = (di - y)
            self.w += eta_n * eps * der * x_aug

# ---------- Dane ----------
def sample_gaussian_modes(n_modes: int, samples_per_mode: int,
                          mu_rng=(-1.0, 1.0), sigma_rng=(0.1, 0.4), rng=None) -> np.ndarray:
    rng = np.random.default_rng(rng)
    X_list = []
    for _ in range(n_modes):
        mu = rng.uniform(mu_rng[0], mu_rng[1], size=2)
        sx = rng.uniform(sigma_rng[0], sigma_rng[1])
        sy = rng.uniform(sigma_rng[0], sigma_rng[1])
        cov = np.diag([sx**2, sy**2])
        Xm = rng.multivariate_normal(mean=mu, cov=cov, size=samples_per_mode)
        X_list.append(Xm)
    return np.vstack(X_list)

def generate_dataset(modes_c0=2, modes_c1=2, spm=80, seed= None):
    """
    seed:
      - None  -> zupełnie losowy zbiór (nowy przy każdym wywołaniu)
      - int   -> powtarzalny zbiór
    """
    rng = np.random.default_rng(seed)
    X0 = sample_gaussian_modes(modes_c0, spm, rng=rng)
    X1 = sample_gaussian_modes(modes_c1, spm, rng=rng)
    y0 = np.zeros(len(X0), dtype=int)
    y1 = np.ones(len(X1), dtype=int)
    X = np.vstack([X0, X1])
    y = np.concatenate([y0, y1])
    return X, y

# ---------- GUI ----------
class NeuronGUI:
    def __init__(self):
        # Parametry domyślne
        self.modes0 = 2
        self.modes1 = 2
        self.spm = 80
        self.eta = 0.2
        self.beta = 2.0
        self.epochs = 50
        self.seed = None
        self.act_name = "logistic"
        self.use_var_eta = False
        self.eta_min = 0.05
        self.eta_max = 0.25
        self.soft_view = False      # False = półpłaszczyzny; True = mapa wartości aktywacji

        # Dane + model
        self.X, self.y = generate_dataset(self.modes0, self.modes1, self.spm, self.seed)
        self.model = SingleNeuron(beta=self.beta, rng=self.seed)

        # Rysunek
        self.fig, self.ax = plt.subplots(figsize=(7.2, 6.4))
        plt.subplots_adjust(left=0.08, right=0.98, top=0.95, bottom=0.32)

        # Cache artystów
        self.bg_im = None
        self.boundary_line = None

        # --- UI ---
        ax_gen   = plt.axes([0.08, 0.25, 0.12, 0.05]);   self.btn_gen   = Button(ax_gen,   "Generate")
        ax_train = plt.axes([0.22, 0.25, 0.12, 0.05]);   self.btn_train = Button(ax_train, "Train (epochs)")
        ax_reset = plt.axes([0.36, 0.25, 0.12, 0.05]);   self.btn_reset = Button(ax_reset, "Reset w")

        ax_modes0 = plt.axes([0.08, 0.17, 0.12, 0.05]);  self.tb_modes0 = TextBox(ax_modes0, "modes C0", initial=str(self.modes0))
        ax_modes1 = plt.axes([0.22, 0.17, 0.12, 0.05]);  self.tb_modes1 = TextBox(ax_modes1, "modes C1", initial=str(self.modes1))
        ax_spm    = plt.axes([0.36, 0.17, 0.12, 0.05]);  self.tb_spm    = TextBox(ax_spm,    "samples/mode", initial=str(self.spm))

        ax_eta    = plt.axes([0.08, 0.10, 0.12, 0.05]);  self.tb_eta    = TextBox(ax_eta,    "η", initial=str(self.eta))
        ax_beta   = plt.axes([0.22, 0.10, 0.12, 0.05]);  self.tb_beta   = TextBox(ax_beta,   "β", initial=str(self.beta))
        ax_ep     = plt.axes([0.36, 0.10, 0.12, 0.05]);  self.tb_ep     = TextBox(ax_ep,     "epochs", initial=str(self.epochs))

        ax_seed   = plt.axes([0.50, 0.17, 0.10, 0.05]);  self.tb_seed   = TextBox(ax_seed,   "seed", initial=str(self.seed))
        ax_eta_min= plt.axes([0.50, 0.10, 0.10, 0.05]);  self.tb_eta_min= TextBox(ax_eta_min,"η_min", initial=str(self.eta_min))
        ax_eta_max= plt.axes([0.62, 0.10, 0.10, 0.05]);  self.tb_eta_max= TextBox(ax_eta_max,"η_max", initial=str(self.eta_max))
        ax_var_eta= plt.axes([0.62, 0.17, 0.10, 0.05]);  self.chk_var   = CheckButtons(ax_var_eta, ["var η"], [self.use_var_eta])

        ax_soft   = plt.axes([0.75, 0.31, 0.20, 0.05]);  self.chk_soft  = CheckButtons(ax_soft, ["soft view"], [self.soft_view])

        ax_act = plt.axes([0.75, 0.08, 0.20, 0.22])
        self.rb_act = RadioButtons(ax_act, labels=["heaviside","logistic","tanh","sin","sign","relu","lrelu"], active=1)

        # Callbacki
        self.btn_gen.on_clicked(self.on_generate)
        self.btn_train.on_clicked(self.on_train)
        self.btn_reset.on_clicked(self.on_reset)
        self.tb_modes0.on_submit(self.on_params)
        self.tb_modes1.on_submit(self.on_params)
        self.tb_spm.on_submit(self.on_params)
        self.tb_eta.on_submit(self.on_params)
        self.tb_beta.on_submit(self.on_params)
        self.tb_ep.on_submit(self.on_params)
        self.tb_seed.on_submit(self.on_params)
        self.tb_eta_min.on_submit(self.on_params)
        self.tb_eta_max.on_submit(self.on_params)
        self.chk_var.on_clicked(self.on_var_eta)
        self.chk_soft.on_clicked(self.on_soft_view)
        self.rb_act.on_clicked(self.on_activation)

        self.redraw_all()

    # ------- pomocnicze -------
    def compute_bounds(self, margin=0.6):
        x_min, y_min = np.min(self.X, axis=0) - margin
        x_max, y_max = np.max(self.X, axis=0) + margin
        return x_min, x_max, y_min, y_max

    def compute_accuracy(self) -> float:
        y_pred = self.model.decision(self.X, act_name=self.act_name)
        return float((y_pred == self.y).mean())

    def _parse_seed_from_text(self):
        """
        Zwraca:
          - None  -> losowy seed (nowe punkty)
          - int   -> powtarzalny seed
        Obsługuje 'długi minus' (U+2212) i spacje.
        """
        txt = (self.tb_seed.text or "").strip().replace("−", "-")
        try:
            val = int(txt)
        except Exception:
            return None  # nieparsowalne => losowo
        return None if val < 0 else val

    # ------- rysowanie -------
    def draw_background(self):
        # siatka do tła
        x_min, x_max, y_min, y_max = self.compute_bounds()
        gx, gy = np.meshgrid(
            np.linspace(x_min, x_max, 300),
            np.linspace(y_min, y_max, 300)
        )
        grid = np.c_[gx.ravel(), gy.ravel()]

        # --- tryb twardy: dwie półpłaszczyzny po znaku s ---
        if not self.soft_view:
            s = self.model.forward_s(grid).reshape(gx.shape)
            bg = np.where(s >= 0, 1.0, 0.0)
            from matplotlib import colors
            if (self.bg_im is None) or (getattr(self.bg_im, "axes", None) is None):
                self.bg_im = self.ax.imshow(
                    bg, origin="lower",
                    extent=(x_min, x_max, y_min, y_max),
                    cmap=colors.ListedColormap(["#ffe6e6", "#e6ffea"]),
                    alpha=0.6, interpolation="nearest"
                )
            else:
                self.bg_im.set_extent((x_min, x_max, y_min, y_max))
                self.bg_im.set_data(bg)

        # --- tryb miękki: mapa wartości wyjścia aktywacji ---
        else:
            if self.act_name == "heaviside":
                val = self.model.predict(grid, act_name="heaviside")
            elif self.act_name == "logistic":
                val = self.model.predict(grid, act_name="logistic")
            elif self.act_name in ("tanh", "sin", "sign"):
                raw = self.model.predict(grid, act_name=self.act_name)  # [-1,1] lub {-1,0,1}
                val = (raw + 1.0) / 2.0                                # na [0,1]
            elif self.act_name in ("relu", "lrelu"):
                s = self.model.forward_s(grid)
                raw = np.where(s > 0, s, 0.01*s if self.act_name=="lrelu" else 0.0)
                p1, p99 = np.percentile(raw, [1, 99])
                denom = max(1e-8, p99 - p1)
                val = np.clip((raw - p1) / denom, 0.0, 1.0)
            else:
                val = self.model.predict(grid, act_name="logistic")

            val = val.reshape(gx.shape)
            if (self.bg_im is None) or (getattr(self.bg_im, "axes", None) is None):
                self.bg_im = self.ax.imshow(
                    val, origin="lower",
                    extent=(x_min, x_max, y_min, y_max),
                    cmap="viridis", alpha=0.75, interpolation="nearest"
                )
            else:
                self.bg_im.set_extent((x_min, x_max, y_min, y_max))
                self.bg_im.set_data(val)

        # linia s=0: y = -(w1/w2) x − b/w2
        if self.boundary_line is not None:
            self.boundary_line.remove()
            self.boundary_line = None
        w1, w2, b = self.model.w
        if abs(w2) > 1e-8:
            xs = np.array([x_min, x_max])
            ys = -(w1 / w2) * xs - b / w2
            (self.boundary_line,) = self.ax.plot(xs, ys, "k--", lw=2, alpha=0.9)

        self.ax.set_xlim(x_min, x_max)
        self.ax.set_ylim(y_min, y_max)

    def draw_points(self):
        X0 = self.X[self.y == 0]
        X1 = self.X[self.y == 1]
        self.ax.scatter(X0[:, 0], X0[:, 1], c="#ff595e", edgecolor="k", label="class 0")
        self.ax.scatter(X1[:, 0], X1[:, 1], c="#1982c4", edgecolor="k", label="class 1")
        self.ax.legend(loc="upper right", fontsize=9)

    def redraw_all(self):
        self.ax.clear()
        # unieważnij cache artystów po clear()
        self.bg_im = None
        self.boundary_line = None

        self.draw_background()
        self.draw_points()
        acc = self.compute_accuracy()
        self.ax.set_title(f"Single neuron — act: {self.act_name}  |  w={np.round(self.model.w,3)}  |  acc={acc:.3f}")
        self.ax.set_xlabel("x1"); self.ax.set_ylabel("x2")
        self.fig.canvas.draw_idle()

    # ------- UI callbacks -------
    def on_params(self, _):
        try:
            self.modes0 = int(self.tb_modes0.text)
            self.modes1 = int(self.tb_modes1.text)
            self.spm    = int(self.tb_spm.text)
            self.eta    = float(self.tb_eta.text)
            self.beta   = float(self.tb_beta.text)
            self.epochs = int(self.tb_ep.text)
            # self.seed nie musi być tu poprawny — do generowania użyjemy parsera
            self.seed   = int(str(self.tb_seed.text).strip().replace("−","-"))
            self.eta_min= float(self.tb_eta_min.text)
            self.eta_max= float(self.tb_eta_max.text)
        except Exception:
            pass
        self.model.beta = self.beta
        self.redraw_all()

    def on_activation(self, label):
        self.act_name = label
        self.redraw_all()

    def on_var_eta(self, _labels):
        self.use_var_eta = not self.use_var_eta

    def on_soft_view(self, _labels):
        self.soft_view = not self.soft_view
        self.redraw_all()

    def on_generate(self, _):
        self.on_params(None)
        # KLUCZ: seed < 0 lub nieparsowalny => None => nowe punkty za każdym razem
        gen_seed = self._parse_seed_from_text()
        self.X, self.y = generate_dataset(self.modes0, self.modes1, self.spm, gen_seed)
        self.model = SingleNeuron(beta=self.beta, rng=gen_seed)
        self.redraw_all()

    def on_reset(self, _):
        self.on_params(None)
        init_seed = self._parse_seed_from_text()  # None => nowe losowe wagi
        self.model = SingleNeuron(beta=self.beta, rng=init_seed)
        self.redraw_all()

    def on_train(self, _):
        self.on_params(None)
        train_act = self.act_name if ACTIVATIONS[self.act_name][2] else "logistic"
        var_eta = {"eta_min": self.eta_min, "eta_max": self.eta_max} if self.use_var_eta else None
        for ep in range(self.epochs):
            self.model.train_epoch(self.X, self.y, eta=self.eta,
                                   act_name=train_act, var_eta=var_eta,
                                   epoch_idx=ep, nmax=self.epochs)
        self.redraw_all()

def run_neuron_gui():
    gui = NeuronGUI()
    plt.show()

if __name__ == "__main__":
    run_neuron_gui()
