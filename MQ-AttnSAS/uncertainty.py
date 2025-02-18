import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import csv
from torch.utils.data import Dataset, DataLoader

def train_confidence_estimator(confidence_model, dataset, batch_size, num_epochs, lr, device):
    """
    Train the ConfidenceEstimator model.

    Args:
        confidence_model (nn.Module): ConfidenceEstimator 模型。
        dataset (Dataset): ConfidenceDataset 数据集。
        batch_size (int): Batch size.
        num_epochs (int): 训练的轮数。
        lr (float): 学习率。
        device (torch.device): 设备信息（CPU/GPU）。
    """
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    optimizer = torch.optim.Adam(confidence_model.parameters(), lr=lr)
    criterion = torch.nn.BCELoss()  # Binary Cross-Entropy Loss for multi-label classification

    confidence_model.to(device)
    confidence_model.train()

    for epoch in range(num_epochs):
        total_loss = 0
        for seq, scores, ground_truth in dataloader:
            optimizer.zero_grad()

            # Forward pass
            predictions = confidence_model(scores)  # 输入主模型的 logits
            loss = criterion(predictions, ground_truth)

            # Backward pass
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        print(f"Epoch {epoch+1}/{num_epochs}, Loss: {total_loss/len(dataloader)}")
        
class ConfidenceEstimator(nn.Module):
    def __init__(self, embed_dim, num_outputs=4, dropout=0.1):
        """
        Confidence Estimation Module to predict Top-K probabilities.

        Args:
            embed_dim (int): Dimensionality of the input embeddings.
            num_outputs (int): Number of outputs (e.g., top1, top5, top10, top20).
            dropout (float): Dropout probability for regularization.
        """
        super(ConfidenceEstimator, self).__init__()
        self.fc1 = nn.Linear(embed_dim * 2, embed_dim)  # Combine features (log_feats + variance)
        self.fc2 = nn.Linear(embed_dim, embed_dim // 2)
        self.fc3 = nn.Linear(embed_dim // 2, num_outputs)  # Output top-k probabilities
        self.dropout = nn.Dropout(dropout)
        self.relu = nn.ReLU()
    
    def forward(self, log_feats, variance):
        """
        Forward pass for confidence estimation.

        Args:
            log_feats: Final feature embeddings from the main model (batch_size, embed_dim).
            variance: Variance over the query dimension (batch_size, embed_dim).

        Returns:
            confidence_scores: Predicted probabilities for top1, top5, top10, top20 (batch_size, num_outputs).
        """
        # Concatenate log_feats and variance
        x = torch.cat([log_feats, variance], dim=-1)  # Shape: (batch_size, embed_dim * 2)
        x = self.dropout(self.relu(self.fc1(x)))
        x = self.dropout(self.relu(self.fc2(x)))
        confidence_scores = torch.sigmoid(self.fc3(x))  # Output probabilities
        return confidence_scores
    

def store_uncertainty_scores(uncertainty_scores, test, output_file=r'.\stat_plot\uncertainty_scores.csv'):
    """
    Stores uncertainty scores into a CSV file.

    Args:
        uncertainty_scores (dict): Dictionary containing lists of uncertainty scores for each type.
        train (dict): Training data, mapping user IDs to their training sequences.
        test (dict): Test data, mapping user IDs to their test items.
        output_file (str): Path to save the CSV file.
    """
    with open(output_file, mode='w', newline='') as file:
        writer = csv.writer(file)
        # Write header row
        writer.writerow([
            "user_id", "item_id", "rank","uncertaintyl","uncertainty_by_dim"
        ])
        # Write uncertainty scores for each user
        for idx, u in enumerate(uncertainty_scores["user_id"]):
            # Ensure there is a corresponding test item for this user
            writer.writerow([
                u, test[u][0],  # User ID and test item ID
                uncertainty_scores["rank"][idx],
                uncertainty_scores["uncertainty"][idx],
                uncertainty_scores["uncertainty_by_dim"][idx],
            ])
        print(f"Uncertainty scores saved to {output_file}")

def calculate_variance(matrix):
    """
    Calculate the variance of a matrix along the rows (i.e., across embeddings).
    Args:
        matrix (torch.Tensor): Embedding matrix of shape [k, d].
    Returns:
        torch.Tensor: Variance vector of shape [d].
    """
    return torch.var(matrix, dim=0, unbiased=False)

def calculate_norm(vec1, vec2):
    """
    Calculate the Euclidean distance between two vectors.
    Args:
        vec1, vec2 (torch.Tensor): Input vectors of shape [d].
    Returns:
        torch.Tensor: Scalar distance.
    """
    return torch.norm(vec1 - vec2, p=2)

def overall_model_uncertainty(F_t, v_gt, R_top_k):
    """
    Overall Model Uncertainty w.r.t Ground Truth.
    Args:
        F_t (torch.Tensor): Prediction vector of shape [d].
        v_gt (torch.Tensor): Ground truth vector of shape [d].
        R_top_k (torch.Tensor): Top-k embedding matrix of shape [k, d].
    Returns:
        torch.Tensor: Scalar uncertainty value.
    """
    variance = calculate_variance(R_top_k)
    numerator = calculate_norm(F_t.squeeze(), v_gt.squeeze())
    denominator = torch.norm(variance, p=2)  # Norm of the variance vector
    return numerator / denominator

def top_k_uncertainty(F_t, v_gt, R_top_k):
    """
    Uncertainty in Top-k Predictions Relative to Ground Truth.
    Args:
        F_t (torch.Tensor): Prediction vector of shape [d].
        v_gt (torch.Tensor): Ground truth vector of shape [d].
        R_top_k (torch.Tensor): Top-k embedding matrix of shape [k, d].
    Returns:
        torch.Tensor: Scalar uncertainty value.
    """
    variance = calculate_variance(R_top_k)
    distances = torch.norm(R_top_k - v_gt.unsqueeze(0), dim=1)  # Distances to ground truth
    normalized_distances = distances / torch.norm(variance, p=2)
    return torch.min(normalized_distances)

def item_embedding_uncertainty(F_t, R_top_k):
    """
    Item Embedding Uncertainty (Radius and Variance).
    Args:
        F_t (torch.Tensor): Prediction vector of shape [d].
        R_top_k (torch.Tensor): Top-k embedding matrix of shape [k, d].
    Returns:
        tuple: (radius_uncertainty, variance_uncertainty)
    """
    # Radius uncertainty
    distances = torch.norm(R_top_k - F_t.unsqueeze(0), dim=1)  # Distances to F_t
    radius_uncertainty = torch.max(distances)
    
    # Variance uncertainty
    variance_uncertainty = calculate_variance(R_top_k)
    
    return radius_uncertainty, variance_uncertainty

def dimensional_uncertainty(F_t, v_gt, R_top_k):
    """
    Dimensional Uncertainty using Hadamard Division.
    Args:
        F_t (torch.Tensor): Prediction vector of shape [d].
        v_gt (torch.Tensor): Ground truth vector of shape [d].
        R_top_k (torch.Tensor): Top-k embedding matrix of shape [k, d].
    Returns:
        torch.Tensor: Vector of uncertainties for each dimension.
    """
    variance = calculate_variance(R_top_k)
    return (F_t - v_gt) / (variance + 1e-8)  # Add a small epsilon to avoid division by zero

def plot_uncertainty_distribution(uncertainty_scores, save_path=None):
    """
    Plots the distribution of uncertainty scores for each uncertainty type.

    Args:
        uncertainty_scores (dict): Dictionary containing lists of uncertainty scores for each type.
        save_path (str): Path to save the plots. If None, plots will be displayed.
    """
    # Define the number of subplots (one for each uncertainty type)
    num_types = len(uncertainty_scores) - 1
    fig, axes = plt.subplots(1, num_types, figsize=(5 * num_types, 5), sharey=True)

    if num_types == 1:
        axes = [axes]  # Ensure axes is always a list for consistency

    # Loop through each uncertainty type
    for i, (unc_type, scores) in enumerate(uncertainty_scores.items()):
        if i == 0: continue
        scores = np.array(scores)

        # Plot histogram
        axes[i-1].hist(scores, bins=50, alpha=0.7, color='blue', edgecolor='black', density=True)
        axes[i-1].set_title(f"Distribution of {unc_type.replace('_', ' ').title()}")
        axes[i-1].set_xlabel("Uncertainty Score")
        axes[i-1].set_ylabel("Density")

        # Add vertical lines for mean, median, and 90th percentile
        mean_score = np.mean(scores)
        median_score = np.median(scores)
        percentile_90 = np.percentile(scores, 90)

        axes[i-1].axvline(mean_score, color='red', linestyle='--', label=f"Mean: {mean_score:.2f}")
        axes[i-1].axvline(median_score, color='green', linestyle='--', label=f"Median: {median_score:.2f}")
        axes[i-1].axvline(percentile_90, color='orange', linestyle='--', label=f"90th Percentile: {percentile_90:.2f}")

        # Add legend
        axes[i-1].legend()

    # Adjust layout
    plt.tight_layout()

    # Save or display the plots
    if save_path:
        plt.savefig(save_path)
        print(f"Uncertainty distribution plots saved to {save_path}")
    else:
        plt.show()