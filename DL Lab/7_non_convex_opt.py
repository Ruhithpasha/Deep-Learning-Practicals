import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D


def non_convex_function(x, y):
    """A non-convex function with multiple local minima"""
    return (x ** 2 + y - 11) ** 2 + (x + y ** 2 - 7) ** 2  # Himmelblau's function


def gradient_descent_visualization():
    # Create a grid of points
    x = np.linspace(-6, 6, 100)
    y = np.linspace(-6, 6, 100)
    X, Y = np.meshgrid(x, y)
    Z = non_convex_function(X, Y)

    # Initialize parameters
    current_pos = np.array([-4.0, -4.0])
    learning_rate = 0.01
    positions = [current_pos.copy()]

    # Gradient descent
    for i in range(100):
        # Calculate gradient numerically
        grad_x = (non_convex_function(current_pos[0] + 0.01, current_pos[1]) -
                  non_convex_function(current_pos[0] - 0.01, current_pos[1])) / 0.02
        grad_y = (non_convex_function(current_pos[0], current_pos[1] + 0.01) -
                  non_convex_function(current_pos[0], current_pos[1] - 0.01)) / 0.02

        # Update position
        current_pos -= learning_rate * np.array([grad_x, grad_y])
        positions.append(current_pos.copy())

    positions = np.array(positions)

    # Plotting
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

    # 3D surface plot
    ax = fig.add_subplot(121, projection='3d')
    ax.plot_surface(X, Y, Z, cmap='viridis', alpha=0.8)
    ax.scatter(positions[:, 0], positions[:, 1],
               non_convex_function(positions[:, 0], positions[:, 1]),
               color='red', s=50, label='Gradient Descent Path')
    ax.set_title('Non-convex Optimization Landscape')
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Loss')

    # 2D contour plot
    ax2.contour(X, Y, Z, levels=50)
    ax2.plot(positions[:, 0], positions[:, 1], 'ro-', markersize=4, linewidth=2)
    ax2.set_title('Gradient Descent Path - Top View')
    ax2.set_xlabel('X')
    ax2.set_ylabel('Y')
    ax2.grid(True)

    plt.tight_layout()
    plt.show()

    print(f"Final position: ({current_pos[0]:.3f}, {current_pos[1]:.3f})")
    print(f"Final loss: {non_convex_function(current_pos[0], current_pos[1]):.3f}")


# Run the visualization
gradient_descent_visualization()