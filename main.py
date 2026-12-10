"""Entry point for the 2D and 3D experiments."""

from numba import config

from experiments import example_2d_a, example_3d_a, example_3d_a_5x


if __name__ == "__main__":
    example_2d_a()
    example_3d_a()
    if config.NUMBA_NUM_THREADS >= 8:
        example_3d_a_5x()
    else:
        print("The 5× comparison requires Numba to allow at least eight threads.")
