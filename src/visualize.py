import matplotlib.pyplot as plt

def plot_model_comparison(results):

    plt.figure(figsize=(8, 5))

    plt.bar(
        results['Model'],
        results['RMSE']
    )

    plt.xlabel("Models")
    plt.ylabel("RMSE")
    plt.title("Model Comparison")

    plt.tight_layout()

    plt.savefig(
        'models/model_comparison.png'
    )

    plt.show()