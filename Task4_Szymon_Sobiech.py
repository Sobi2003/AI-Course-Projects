import numpy as np
import matplotlib
try:
    matplotlib.use("TkAgg")
except Exception:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.widgets import Button, TextBox, RadioButtons

# -------------------- Narzędzia: aktywacje --------------------
def sigmoid(s):
    return 1.0 / (1.0 + np.exp(-s))

def d_sigmoid_from_y(y):
    # zakładamy, że podajemy już y = sigmoid(s)
    return y * (1.0 - y)

# -------------------- Sieć MLP --------------------
class ShallowFCNet:
    """
    Sieć w pełni połączona (do 5 warstw łącznie), bias włączony przez augmentację.
    Architektura: [in_dim, h1, h2, ..., out_dim]  -- out_dim = 2
    Aktywacja: logistyczna na wszystkich warstwach.
    """
    def __init__(self, layer_sizes, rng=None, w_scale=0.5):
        self.layer_sizes = layer_sizes[:]  # np. [2, 8, 8, 2]
        self.rng = np.random.default_rng(rng)
        self.weights = []  # list of (D_in+1, D_out)
        for i in range(len(layer_sizes) - 1):
            din = layer_sizes[i]
            dout = layer_sizes[i+1]
            W = self.rng.normal(0.0, w_scale, size=(din + 1, dout))
            self.weights.append(W)

    def forward(self, X):
        """
        X: (N, D_in)
        Zwraca: listę krotek (S, Y) dla każdej warstwy (do backprop),
        gdzie Y to wyjście po sigmoidzie, S = przed aktywacją.
        """
        acts = []
        A = X
        for W in self.weights:
            A_aug = np.c_[A, np.ones(len(A))]      # dodaj bias
            S = A_aug @ W                          # (N, D_out)
            Y = sigmoid(S)
            acts.append((S, Y, A_aug))             # przechowaj też A_aug (wejście rozszerzone)
            A = Y
        return acts  # ostatni Y to wyjście sieci

    def predict_proba(self, X):
        # zwraca (N, 2): pewności dla klas 0/1
        acts = self.forward(X)
        return acts[-1][1]

    def predict_label(self, X):
        p = self.predict_proba(X)
        return np.argmax(p, axis=1)

    def fit_epoch(self, X, D, lr=0.1, batch_size=32, shuffle=True):
        """
        Jedna epoka SGD mini-batch, błąd MSE (sumarycznie po 2 wyjściach).
        D: one-hot (N,2)
        """
        N = len(X)
        idx = np.arange(N)
        if shuffle:
            np.random.shuffle(idx)
        Xs = X[idx]
        Ds = D[idx]

        for b in range(0, N, batch_size):
            xb = Xs[b:b+batch_size]
            db = Ds[b:b+batch_size]
            B = len(xb)
            if B == 0:
                continue

            # forward
            acts = self.forward(xb)

            # -------- backprop --------
            grads = [None] * len(self.weights)

            # output layer delta: dE/dS = (Y - D) * sigmoid'(S)
            Y_out = acts[-1][1]
            delta = (Y_out - db) * d_sigmoid_from_y(Y_out)  # (B, out_dim)

            # gradient for output weights uses input to that layer (already augmented)
            grads[-1] = (acts[-1][2].T @ delta) / B

            # hidden layers (from last-1 down to 0)
            for l in range(len(self.weights) - 2, -1, -1):
                # propagate through weights of next layer (skip bias row)
                W_next_no_bias = self.weights[l + 1][:-1, :]
                Y_l = acts[l][1]
                delta = (delta @ W_next_no_bias.T) * d_sigmoid_from_y(Y_l)

                # gradient for W_l uses input to layer l (already augmented)
                grads[l] = (acts[l][2].T @ delta) / B

            # update
            for i in range(len(self.weights)):
                self.weights[i] -= lr * grads[i]

# -------------------- Dane 2D: Gaussy wielomodalne --------------------
def sample_gaussian_modes(n_modes, samples_per_mode, mu_rng=(-1.0, 1.0), sigma_rng=(0.1, 0.4), rng=None):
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

def generate_toy2d(modes_c0=2, modes_c1=2, spm=80, seed=42):
    rng = np.random.default_rng(seed)
    X0 = sample_gaussian_modes(modes_c0, spm, rng=rng)
    X1 = sample_gaussian_modes(modes_c1, spm, rng=rng)
    y0 = np.zeros(len(X0), dtype=int)
    y1 = np.ones(len(X1), dtype=int)
    X = np.vstack([X0, X1])
    y = np.concatenate([y0, y1])
    # one-hot do 2 neuronów wyjściowych
    D = np.zeros((len(y), 2), dtype=float)
    D[np.arange(len(y)), y] = 1.0
    return X, y, D

# -------------------- MNIST loader --------------------
def load_mnist(limit=None):
    """
    Próbuje załadować MNIST:
    1) scikit-learn: fetch_openml("mnist_784")
    2) tensorflow.keras.datasets.mnist
    3) lokalne pliki .npz: 'mnist_train.npz' / 'mnist_test.npz' (X(?,784), y)
    Zwraca: (X_train, y_train_onehot, X_test, y_test_onehot)
    """
    # spróbuj przez scikit-learn
    try:
        from sklearn.datasets import fetch_openml
        mnist = fetch_openml('mnist_784', version=1, as_frame=False)
        X = mnist['data'].astype(np.float32) / 255.0
        y = mnist['target'].astype(int)
        # podział 60k/10k (klasyczny)
        X_train, y_train = X[:60000], y[:60000]
        X_test, y_test = X[60000:], y[60000:]
        # one-hot do 2-wyjściowej sieci? W zadaniu mamy 2 klasy — ale MNIST ma 10.
        # Zgodnie z treścią: "output ... two values describing the confidence that the network belongs to each class".
        # Dla MNIST więc pokażemy binary classification (np. cyfry {0..4} vs {5..9}) by pozostać przy 2 wyjściach.
        y_train_bin = (y_train >= 5).astype(int)
        y_test_bin = (y_test >= 5).astype(int)
        D_tr = np.zeros((len(y_train_bin), 2), dtype=float)
        D_tr[np.arange(len(y_train_bin)), y_train_bin] = 1.0
        D_te = np.zeros((len(y_test_bin), 2), dtype=float)
        D_te[np.arange(len(y_test_bin)), y_test_bin] = 1.0

        if limit is not None:
            X_train, D_tr = X_train[:limit], D_tr[:limit]
            X_test, D_te = X_test[:limit//6], D_te[:limit//6]  # proporcjonalnie mniej testu

        return X_train, D_tr, X_test, D_te
    except Exception:
        pass

    # spróbuj przez tensorflow.keras
    try:
        from tensorflow.keras.datasets import mnist as tf_mnist
        (x_tr, y_tr), (x_te, y_te) = tf_mnist.load_data()
        X_train = x_tr.reshape(-1, 784).astype(np.float32) / 255.0
        X_test  = x_te.reshape(-1, 784).astype(np.float32) / 255.0
        y_train_bin = (y_tr >= 5).astype(int)
        y_test_bin = (y_te >= 5).astype(int)
        D_tr = np.zeros((len(y_train_bin), 2), dtype=float)
        D_tr[np.arange(len(y_train_bin)), y_train_bin] = 1.0
        D_te = np.zeros((len(y_test_bin), 2), dtype=float)
        D_te[np.arange(len(y_test_bin)), y_test_bin] = 1.0
        if limit is not None:
            X_train, D_tr = X_train[:limit], D_tr[:limit]
            X_test, D_te = X_test[:limit//6], D_te[:limit//6]
        return X_train, D_tr, X_test, D_te
    except Exception:
        pass

    # spróbuj lokalnych plików .npz
    try:
        tr = np.load('mnist_train.npz')
        te = np.load('mnist_test.npz')
        X_train = tr['X'].astype(np.float32) / 255.0
        y_train = tr['y'].astype(int)
        X_test  = te['X'].astype(np.float32) / 255.0
        y_test  = te['y'].astype(int)
        y_train_bin = (y_train >= 5).astype(int)
        y_test_bin = (y_test >= 5).astype(int)
        D_tr = np.zeros((len(y_train_bin), 2), dtype=float)
        D_tr[np.arange(len(y_train_bin)), y_train_bin] = 1.0
        D_te = np.zeros((len(y_test_bin), 2), dtype=float)
        D_te[np.arange(len(y_test_bin)), y_test_bin] = 1.0
        if limit is not None:
            X_train, D_tr = X_train[:limit], D_tr[:limit]
            X_test, D_te = X_test[:limit//6], D_te[:limit//6]
        return X_train, D_tr, X_test, D_te
    except Exception:
        pass

    raise RuntimeError("Nie udało się wczytać MNIST (sklearn/tensorflow/lokalne .npz). Zainstaluj scikit-learn lub dostarcz pliki.")

# -------------------- GUI --------------------
class NN_GUI:
    def __init__(self):
        # Parametry danych 2D
        self.modes0 = 2
        self.modes1 = 2
        self.spm = 80
        self.seed = 42

        # Parametry sieci
        self.hidden_str = "8,8"   # domyślnie dwie ukryte po 8
        self.lr = 0.2
        self.epochs = 30
        self.batch = 32

        # Dataset: 'Toy2D' lub 'MNIST'
        self.dataset = "Toy2D"

        # Dane
        self.X2, self.y2, self.D2 = generate_toy2d(self.modes0, self.modes1, self.spm, self.seed)
        # Sieć: in=2, out=2
        self.net = self._build_net_for_2d()

        # MNIST bufory (lazy-load)
        self.Xtr_m, self.Dtr_m, self.Xte_m, self.Dte_m = None, None, None, None

        # Rysunek
        self.fig, self.ax = plt.subplots(figsize=(7.5, 6.5))
        plt.subplots_adjust(left=0.08, right=0.98, top=0.93, bottom=0.30)

        # --- UI ---
        ax_ds   = plt.axes([0.08, 0.23, 0.22, 0.06]); self.rb_ds = RadioButtons(ax_ds, labels=["Toy2D","MNIST"], active=0)
        ax_gen  = plt.axes([0.32, 0.23, 0.12, 0.06]); self.btn_gen = Button(ax_gen,  "Generate (2D)")
        ax_init = plt.axes([0.46, 0.23, 0.12, 0.06]); self.btn_init= Button(ax_init, "Init Net")
        ax_trn  = plt.axes([0.60, 0.23, 0.12, 0.06]); self.btn_trn = Button(ax_trn,  "Train (epochs)")
        ax_mni  = plt.axes([0.74, 0.23, 0.18, 0.06]); self.btn_mni = Button(ax_mni,  "Load MNIST")

        ax_m0 = plt.axes([0.08, 0.16, 0.12, 0.05]); self.tb_m0 = TextBox(ax_m0, "modes C0", initial=str(self.modes0))
        ax_m1 = plt.axes([0.22, 0.16, 0.12, 0.05]); self.tb_m1 = TextBox(ax_m1, "modes C1", initial=str(self.modes1))
        ax_sp = plt.axes([0.36, 0.16, 0.12, 0.05]); self.tb_sp = TextBox(ax_sp, "samples/mode", initial=str(self.spm))
        ax_sd = plt.axes([0.50, 0.16, 0.12, 0.05]); self.tb_sd = TextBox(ax_sd, "seed", initial=str(self.seed))

        ax_hs = plt.axes([0.08, 0.09, 0.26, 0.05]); self.tb_hs = TextBox(ax_hs, "hidden sizes", initial=self.hidden_str)
        ax_lr = plt.axes([0.36, 0.09, 0.12, 0.05]); self.tb_lr = TextBox(ax_lr, "lr", initial=str(self.lr))
        ax_ep = plt.axes([0.50, 0.09, 0.12, 0.05]); self.tb_ep = TextBox(ax_ep, "epochs", initial=str(self.epochs))
        ax_bs = plt.axes([0.64, 0.09, 0.12, 0.05]); self.tb_bs = TextBox(ax_bs, "batch", initial=str(self.batch))

        # Callbacks
        self.rb_ds.on_clicked(self.on_dataset)
        self.btn_gen.on_clicked(self.on_generate_2d)
        self.btn_init.on_clicked(self.on_init_net)
        self.btn_trn.on_clicked(self.on_train)
        self.btn_mni.on_clicked(self.on_load_mnist)

        self.tb_m0.on_submit(self.on_params)
        self.tb_m1.on_submit(self.on_params)
        self.tb_sp.on_submit(self.on_params)
        self.tb_sd.on_submit(self.on_params)
        self.tb_hs.on_submit(self.on_params)
        self.tb_lr.on_submit(self.on_params)
        self.tb_ep.on_submit(self.on_params)
        self.tb_bs.on_submit(self.on_params)

        self.redraw_all()

    # ---------- pomocnicze ----------
    def _parse_hidden(self, s):
        # np. "8,8,16" -> [8,8,16]
        try:
            xs = [int(t.strip()) for t in str(s).split(",") if t.strip()!=""]
        except Exception:
            xs = [8,8]
        # limit: max 3 ukryte (łącznie do 5 warstw)
        xs = xs[:3]
        if len(xs) == 0:
            xs = [8]
        return xs

    def _build_net_for_2d(self):
        hs = self._parse_hidden(self.hidden_str)
        layer_sizes = [2] + hs + [2]
        return ShallowFCNet(layer_sizes, rng=self.seed)

    def _build_net_for_mnist(self, input_dim=784):
        hs = self._parse_hidden(self.hidden_str)
        layer_sizes = [input_dim] + hs + [2]
        return ShallowFCNet(layer_sizes, rng=self.seed)

    def compute_bounds(self, margin=0.6):
        x_min, y_min = np.min(self.X2, axis=0) - margin
        x_max, y_max = np.max(self.X2, axis=0) + margin
        return x_min, x_max, y_min, y_max

    def accuracy_on_2d(self):
        preds = self.net.predict_label(self.X2)
        return float((preds == self.y2).mean())

    def accuracy_on_mnist(self):
        if self.Xte_m is None:
            return None
        preds = self.net.predict_label(self.Xte_m)
        y = np.argmax(self.Dte_m, axis=1)
        return float((preds == y).mean())

    # ---------- rysowanie ----------
    def draw_2d_background(self):
        x_min, x_max, y_min, y_max = self.compute_bounds()
        gx, gy = np.meshgrid(
            np.linspace(x_min, x_max, 300),
            np.linspace(y_min, y_max, 300)
        )
        grid = np.c_[gx.ravel(), gy.ravel()]
        proba = self.net.predict_proba(grid)
        lab = np.argmax(proba, axis=1).reshape(gx.shape).astype(float)
        # tło: 0/1
        self.ax.imshow(
            lab, origin="lower",
            extent=(x_min, x_max, y_min, y_max),
            alpha=0.50, interpolation="nearest"
        )

        # (opcjonalnie) granica decyzyjna mogłaby być konturem, ale imshow wystarczy
        self.ax.set_xlim(x_min, x_max)
        self.ax.set_ylim(y_min, y_max)

    def draw_2d_points(self):
        X0 = self.X2[self.y2 == 0]
        X1 = self.X2[self.y2 == 1]
        self.ax.scatter(X0[:,0], X0[:,1], label="class 0")
        self.ax.scatter(X1[:,0], X1[:,1], label="class 1")
        self.ax.legend(loc="upper right", fontsize=9)

    def redraw_all(self):
        self.ax.clear()
        if self.dataset == "Toy2D":
            self.draw_2d_background()
            self.draw_2d_points()
            acc = self.accuracy_on_2d()
            self.ax.set_title(f"Toy2D | net: {self.net.layer_sizes} | acc={acc:.3f}")
            self.ax.set_xlabel("x1"); self.ax.set_ylabel("x2")
        else:
            # na MNIST nie mamy 2D granicy; pokazujemy info tekstowe
            acc = self.accuracy_on_mnist()
            title = f"MNIST (binary 0-4 vs 5-9) | net: {self.net.layer_sizes}"
            if acc is not None:
                title += f" | test acc={acc:.3f}"
            self.ax.text(0.5, 0.6, "MNIST mode\n(no 2D boundary)", ha="center", va="center", fontsize=16, transform=self.ax.transAxes)
            self.ax.set_title(title)
            self.ax.set_xticks([]); self.ax.set_yticks([])
        self.fig.canvas.draw_idle()

    # ---------- zdarzenia UI ----------
    def on_params(self, _):
        try:
            self.modes0 = int(self.tb_m0.text)
            self.modes1 = int(self.tb_m1.text)
            self.spm    = int(self.tb_sp.text)
            self.seed   = int(self.tb_sd.text)
            self.hidden_str = str(self.tb_hs.text)
            self.lr     = float(self.tb_lr.text)
            self.epochs = int(self.tb_ep.text)
            self.batch  = int(self.tb_bs.text)
        except Exception:
            pass
        self.redraw_all()

    def on_dataset(self, label):
        self.dataset = label
        # dopasuj wejście sieci
        if self.dataset == "Toy2D":
            self.net = self._build_net_for_2d()
        else:
            # jeśli już mamy MNIST — użyj input=784, inaczej też przygotuj
            self.net = self._build_net_for_mnist()
        self.redraw_all()

    def on_generate_2d(self, _):
        self.on_params(None)
        self.X2, self.y2, self.D2 = generate_toy2d(self.modes0, self.modes1, self.spm, self.seed)
        # po wygenerowaniu — inicjalizuj od nowa net dla 2D
        self.net = self._build_net_for_2d()
        self.redraw_all()

    def on_init_net(self, _):
        self.on_params(None)
        if self.dataset == "Toy2D":
            self.net = self._build_net_for_2d()
        else:
            self.net = self._build_net_for_mnist()
        self.redraw_all()

    def on_train(self, _):
        self.on_params(None)
        if self.dataset == "Toy2D":
            for _ in range(self.epochs):
                self.net.fit_epoch(self.X2, self.D2, lr=self.lr, batch_size=self.batch, shuffle=True)
            self.redraw_all()
        else:
            if self.Xtr_m is None:
                # spróbuj załadować mały subset automatycznie, by szybciej zobaczyć efekt
                try:
                    self.Xtr_m, self.Dtr_m, self.Xte_m, self.Dte_m = load_mnist(limit=20000)
                except Exception as e:
                    self.ax.set_title(f"MNIST load error: {e}")
                    self.fig.canvas.draw_idle()
                    return
                # przebuduj sieć na 784 wejścia
                self.net = self._build_net_for_mnist(input_dim=self.Xtr_m.shape[1])

            for _ in range(self.epochs):
                self.net.fit_epoch(self.Xtr_m, self.Dtr_m, lr=self.lr, batch_size=self.batch, shuffle=True)
            self.redraw_all()

    def on_load_mnist(self, _):
        self.on_params(None)
        try:
            self.Xtr_m, self.Dtr_m, self.Xte_m, self.Dte_m = load_mnist(limit=None)  # pełny
            # przebuduj sieć na 784 wejść
            self.net = self._build_net_for_mnist(input_dim=self.Xtr_m.shape[1])
            self.dataset = "MNIST"
            # zaznacz radio na MNIST (hack: ustaw aktywną etykietę)
            # (w starych Matplotlib trzeba ręcznie)
            self.redraw_all()
        except Exception as e:
            self.ax.set_title(f"MNIST load error: {e}")
            self.fig.canvas.draw_idle()

def run_app():
    gui = NN_GUI()
    plt.show()

if __name__ == "__main__":
    run_app()
