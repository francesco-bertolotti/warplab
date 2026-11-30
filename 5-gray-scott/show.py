import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter

def show(frames, fps=30, cmap="magma"):
    frames = [f.cpu().numpy() for f in frames]
    vmax = max(f.max() for f in frames)

    fig, ax = plt.subplots(figsize=(8, 8))
    ax.axis("off")
    img = ax.imshow(frames[0], cmap=cmap, vmin=0, vmax=vmax)

    def update(i):
        img.set_data(frames[i])
        return [img]

    anim = FuncAnimation(fig, update, frames=len(frames), interval=1000 / fps, blit=True)
    plt.show()
    return anim
