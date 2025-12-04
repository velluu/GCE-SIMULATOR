import numpy as np
import pygame
import matplotlib.pyplot as plt
import math


W, H = 10, 10
RES_WIDTH = 3
DT = 0.2

N_RES = 1000

ENTER_RATE = 2.0
EXIT_RATE  = 2.0

ANIMATION_FRAMES = 15000
EQUILIBRIUM_CHECK_WINDOW = 200
EQUILIBRIUM_TOLERANCE = 0.20

SCALE = 60
SCREEN_WIDTH = int((W + RES_WIDTH) * SCALE)
SCREEN_HEIGHT = int(H * SCALE)
FPS = 60


sys_pos = np.empty((0, 2))
sys_vel = np.empty((0, 2))

res_pos = np.column_stack([
    np.random.uniform(W, W+RES_WIDTH, N_RES),
    np.random.uniform(0, H, N_RES)
])
res_vel = np.column_stack([
    np.random.normal(0, 1, N_RES),
    np.random.normal(0, 1, N_RES)
])

N_history = []
equilibrium_reached = False
equilibrium_frame = 0

#TO AVOID HEAVY CALCULATIONS
#FOR LARGE N WE USE STIRLINGS APPROXIMATION
def log_factorial(n):
    n = np.asarray(n, dtype=float)

    out = np.zeros_like(n)
    small = n < 50
    big = ~small

    if np.any(small):
        small_vals = n[small].astype(int)
        out[small] = np.log(np.array([math.factorial(i) for i in small_vals], dtype=float))

    if np.any(big):
        nb = n[big]
        out[big] = nb*np.log(nb) - nb + 0.5*np.log(2*np.pi*nb)

    return out


pygame.init()
screen = pygame.display.set_mode((0, 0), pygame.FULLSCREEN)
SCREEN_WIDTH = screen.get_width()
SCREEN_HEIGHT = screen.get_height()
SCALE = min(SCREEN_WIDTH / (W + RES_WIDTH), SCREEN_HEIGHT / H) * 0.9
pygame.display.set_caption("Grand Canonical Ensemble Simulation")
clock = pygame.time.Clock()
font = pygame.font.Font(None, 36)

BLACK = (0, 0, 0)
WHITE = (255, 255, 255)
BLUE = (50, 120, 255)
RED = (255, 80, 80)
GRAY = (100, 100, 100)


def run_simulation():
    global sys_pos, sys_vel, res_pos, res_vel, equilibrium_reached, equilibrium_frame
    
    running = True
    frame = 0
    
    while running and frame < ANIMATION_FRAMES:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE or event.key == pygame.K_q:
                    running = False
        
        if len(sys_pos) > 0:
            sys_pos += sys_vel * DT

            mask_x = (sys_pos[:,0] < 0) | (sys_pos[:,0] > W)
            mask_y = (sys_pos[:,1] < 0) | (sys_pos[:,1] > H)

            sys_vel[mask_x, 0] *= -1
            sys_vel[mask_y, 1] *= -1

            sys_pos[:,0] = np.clip(sys_pos[:,0], 0, W)
            sys_pos[:,1] = np.clip(sys_pos[:,1], 0, H)

        res_pos += res_vel * DT

        mask_rx = (res_pos[:,0] < W) | (res_pos[:,0] > W+RES_WIDTH)
        mask_ry = (res_pos[:,1] < 0) | (res_pos[:,1] > H)

        res_vel[mask_rx, 0] *= -1
        res_vel[mask_ry, 1] *= -1

        res_pos[:,0] = np.clip(res_pos[:,0], W, W+RES_WIDTH)
        res_pos[:,1] = np.clip(res_pos[:,1], 0, H)


        entry = (np.random.rand(len(res_pos)) < ENTER_RATE * DT) & (res_pos[:,0] <= W + 0.5)
        entering = np.where(entry)[0]

        if len(entering) > 0:
            new_sys_pos = res_pos[entering].copy()
            new_sys_pos[:,0] = W - 0.01 
            
            sys_pos = np.vstack([sys_pos, new_sys_pos])
            sys_vel = np.vstack([sys_vel, res_vel[entering]])


            keep_res = np.ones(len(res_pos), dtype=bool)
            keep_res[entering] = False
            res_pos = res_pos[keep_res]
            res_vel = res_vel[keep_res]

        if len(sys_pos) > 0:
            exit_mask = (np.random.rand(len(sys_pos)) < EXIT_RATE * DT) & (sys_pos[:,0] >= W - 0.5)
            exiting = np.where(exit_mask)[0]

            if len(exiting) > 0:
                new_res_pos = sys_pos[exiting].copy()
                new_res_pos[:,0] = W + 0.01
                
                res_pos = np.vstack([res_pos, new_res_pos])
                res_vel = np.vstack([res_vel, sys_vel[exiting]])

                keep = np.ones(len(sys_pos), dtype=bool)
                keep[exiting] = False

                sys_pos = sys_pos[keep]
                sys_vel = sys_vel[keep]

        N_history.append(len(sys_pos))

        if not equilibrium_reached and len(N_history) >= EQUILIBRIUM_CHECK_WINDOW:
            recent = np.array(N_history[-EQUILIBRIUM_CHECK_WINDOW:])
            mean_N = recent.mean()
            if mean_N > 0:
                std_N = recent.std()
                cv = std_N / mean_N
                if cv < EQUILIBRIUM_TOLERANCE:
                    equilibrium_reached = True
                    equilibrium_frame = frame
                    print(f"Equilibrium reached at frame {frame} with N ≈ {mean_N:.1f} (CV = {cv:.3f})")

        screen.fill(BLACK)
        
        pygame.draw.rect(screen, WHITE, (0, 0, W * SCALE, H * SCALE), 2)
        
        pygame.draw.rect(screen, GRAY, (W * SCALE, 0, RES_WIDTH * SCALE, H * SCALE), 1)
        
        if len(sys_pos) > 0:
            for pos in sys_pos:
                x = int(pos[0] * SCALE)
                y = int(pos[1] * SCALE)
                pygame.draw.circle(screen, BLUE, (x, y), 3)
        
        for pos in res_pos:
            x = int(pos[0] * SCALE)
            y = int(pos[1] * SCALE)
            pygame.draw.circle(screen, RED, (x, y), 2)
        
        if equilibrium_reached:
            eq_samples = frame - equilibrium_frame
            status = f"EQUILIBRIUM: {eq_samples} samples | N = {len(sys_pos)}"
        else:
            status = f"Equilibrating... | N = {len(sys_pos)}"
        
        text = font.render(status, True, WHITE)
        screen.blit(text, (10, 10))
        
        frame_text = font.render(f"Frame: {frame}/{ANIMATION_FRAMES}", True, WHITE)
        screen.blit(frame_text, (10, 40))
        
        pygame.display.flip()
        clock.tick(FPS)
        
        frame += 1
    
    pygame.quit()
    return running


if run_simulation():

    N_history = np.array(N_history)

    if equilibrium_reached:
        cut = equilibrium_frame
        print(f"Using data from frame {cut} onwards for analysis")
        print(f"Total equilibrium samples collected: {len(N_history) - cut}")
    else:
        cut = len(N_history)//5
        print(f"No equilibrium detected, using last 80% of data")
        print(f"Samples used for analysis: {len(N_history) - cut}")

    steady = N_history[cut:]
    lam = steady.mean()

    k = np.arange(0, steady.max()+1)
    log_p = k*np.log(lam) - lam - log_factorial(k)
    poisson = np.exp(log_p)

    plt.figure(figsize=(10,5))
    plt.subplot(1, 2, 1)
    plt.plot(steady, lw=1)
    plt.title("N(t) After Equilibration")
    plt.xlabel("Time Step")
    plt.ylabel("N")
    plt.grid()

    plt.subplot(1, 2, 2)
    plt.hist(steady, bins=range(0, steady.max()+2), density=True, alpha=0.6, label="Observed")
    plt.plot(k, poisson, "r-o", label=f"Poisson(λ={lam:.2f})")
    plt.title(f"Final Distribution ({len(steady)} samples)")
    plt.xlabel("N")
    plt.ylabel("Probability")
    plt.legend()
    plt.grid(alpha=0.3)

    plt.tight_layout()
    plt.show()
else:
    print("Simulation closed early by user")
