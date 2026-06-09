import numpy as np
import sounddevice as sd
import pygame
import sys
import random
from pygame.locals import *
from queue import SimpleQueue

# ------------------ Configurações ------------------ #
FS = 44100
BLOCK = 1024
NFFT = BLOCK
PRE_EMPH = 0.97
EPS = 1e-8

BANDS = {
    "bass": (80, 200),
    "mid": (200, 2000),
    "treble": (2000, 18000)
}

WIDTH, HEIGHT = 1280, 720
FPS = 60
BACKGROUND_COLOR = (0, 0, 0)

limiar_db = -5  # Ajustável com ↑/↓

MAX_EFFECTS = {
    "bass": 20,
    "mid": 30,
    "treble": 50
}

# ------------------ Pré-cálculos ------------------ #
window = np.hanning(NFFT)
freqs = np.fft.rfftfreq(NFFT, 1.0 / FS)
band_masks = np.array([(freqs >= low) & (freqs <= high) for low, high in BANDS.values()], dtype=bool)

effects = {band: [] for band in BANDS}
spawn_queue = SimpleQueue()

# Posições fixas para quadrados verdes (bordas)
mid_positions = [
    (100, 100), (WIDTH // 2, 100), (WIDTH - 100, 100),
    (100, HEIGHT // 2), (WIDTH - 100, HEIGHT // 2),
    (100, HEIGHT - 100), (WIDTH // 2, HEIGHT - 100), (WIDTH - 100, HEIGHT - 100)
]

# Colunas fixas para linhas azuis
treble_columns = [WIDTH // 4, WIDTH // 2, 3 * WIDTH // 4]

# ------------------ Funções Auxiliares ------------------ #
def band_energies_db(indata):
    x = indata[:, 0].astype(np.float32)
    x -= np.mean(x)
    if PRE_EMPH > 0:
        x = np.concatenate([[0.0], x[1:] - PRE_EMPH * x[:-1]])
    xw = x * window
    power = np.abs(np.fft.rfft(xw)) ** 2
    bands_power = [np.sqrt(np.mean(power[mask])) + EPS for mask in band_masks]
    total = np.sqrt(np.mean(power) + EPS)
    bands_power = np.array(bands_power, dtype=np.float32) / (total + EPS)
    return 10.0 * np.log10(bands_power + EPS)

# ------------------ Classes ------------------ #
class VisualEffect:
    __slots__ = ("alpha", "life")
    def __init__(self):
        self.alpha = 255
        self.life = 1.0
    def update_alpha(self, decay):
        self.life -= decay
        self.alpha = int(255 * self.life)
        return self.life > 0

class BassCircle(VisualEffect):
    def __init__(self, power):
        super().__init__()
        self.radius = 50 * power
    def update(self):
        self.radius += 8
        return self.update_alpha(0.02)
    def draw(self, layer):
        pygame.draw.circle(layer, (232, 104, 0, self.alpha), (WIDTH // 2, HEIGHT // 2), int(self.radius), 2)

class MidSquare(VisualEffect):
    def __init__(self, pos, power):
        super().__init__()
        self.pos = pos
        self.size = int(40 + power * 60)
    def update(self):
        return self.update_alpha(0.03)
    def draw(self, layer):
        x, y = self.pos
        rect = pygame.Rect(x - self.size // 2, y - self.size // 2, self.size, self.size)
        pygame.draw.rect(layer, (0, 255, 0, self.alpha), rect)

class TrebleLine(VisualEffect):
    def __init__(self, x, power, direction, max_height=250):
        super().__init__()
        self.x = x
        self.height = int(50 + power * 150)
        self.min_height = 25
        self.max_height = max_height  # agora configurável
        self.direction = direction
        self.speed = 4

    def update(self):
        self.height += self.speed * self.direction
        if self.height >= self.max_height:
            self.height = self.max_height
            self.direction = -1
        elif self.height <= self.min_height:
            self.height = self.min_height
            self.direction = 1
        return self.update_alpha(0.02)

    def draw(self, layer):
        y1 = HEIGHT // 2 - self.height // 2
        y2 = HEIGHT // 2 + self.height // 2
        pygame.draw.line(layer, (0, 0, 255, self.alpha), (self.x, y1), (self.x, y2), 4)

# ------------------ Callback ------------------ #
def audio_callback(indata, frames, time, status):
    if status:
        print(status)
    bands_db = band_energies_db(indata)
    for i, band in enumerate(BANDS):
        power = bands_db[i]
        if power > limiar_db:
            intensity = float(np.log1p(max(0.0, power - limiar_db)))
            spawn_queue.put((band, intensity))

# ------------------ Main ------------------ #
def main():
    global limiar_db
    pygame.init()
    screen = pygame.display.set_mode((WIDTH, HEIGHT), DOUBLEBUF)
    pygame.display.set_caption("Visualizador Estático")
    clock = pygame.time.Clock()
    font = pygame.font.SysFont(None, 36)
    fx_layer = pygame.Surface((WIDTH, HEIGHT), SRCALPHA)

    print(sd.query_devices())
    stream = sd.InputStream(callback=audio_callback, channels=1, samplerate=FS, blocksize=BLOCK, dtype='float32')
    stream.start()

    running = True
    while running:
        for event in pygame.event.get():
            if event.type == QUIT:
                running = False
            elif event.type == KEYDOWN:
                if event.key == K_UP:
                    limiar_db += 1
                elif event.key == K_DOWN:
                    limiar_db -= 1

        # Consome fila
        while not spawn_queue.empty():
            band, intensity = spawn_queue.get_nowait()
            if len(effects[band]) >= MAX_EFFECTS[band]:
                continue
            if band == "bass":
                effects["bass"].append(BassCircle(intensity))
            elif band == "mid":
                pos = random.choice(mid_positions)
                effects["mid"].append(MidSquare(pos, intensity))
            elif band == "treble":
                col = random.choice(treble_columns)
                direction = 1 if treble_columns.index(col) % 2 == 0 else -1
                # Se for a coluna do meio, define max_height menor
                if col == WIDTH // 2:
                    effects["treble"].append(TrebleLine(col, intensity, direction, max_height=100))
                else:
                    effects["treble"].append(TrebleLine(col, intensity, direction, max_height=400))



        # Update & Draw
        screen.fill(BACKGROUND_COLOR)
        fx_layer.fill((0, 0, 0, 0))
        for band in effects:
            alive = []
            for eff in effects[band]:
                if eff.update():
                    eff.draw(fx_layer)
                    alive.append(eff)
            effects[band] = alive
        screen.blit(fx_layer, (0, 0))

        text = font.render(f"Limiar: {limiar_db} dB", True, (255, 255, 255))
        screen.blit(text, (10, 10))

        pygame.display.flip()
        clock.tick(FPS)

    stream.stop()
    stream.close()
    pygame.quit()
    sys.exit()

if __name__ == "__main__":
    main()
