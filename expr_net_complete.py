"""
EXPR-NET: Deep Learning-Based Gene Expression Intelligence for Disease Phenotyping

A comprehensive implementation of the EXPR-NET framework for cancer classification
from gene expression data. This model integrates:
1. Multi-Scale Convolutional Encoder
2. Transformer-based Self-Attention
3. Variational Autoencoder (VAE) Module
4. Attention-Guided Classification
5. Grad-CAM Explainability

Dataset: Gene Expression Cancer RNA-Seq (TCGA Pan-Cancer)
- 801 samples, 20,531 genes, 5 cancer types (BRCA, KIRC, COAD, LUAD, PRAD)

Author: Implementation based on EXPR-NET paper
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_curve, auc,
    matthews_corrcoef, balanced_accuracy_score
)
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
import warnings
warnings.filterwarnings('ignore')

# Set random seeds for reproducibility
SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

# Device configuration
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")


# =============================================================================
# DATA LOADING AND PREPROCESSING
# =============================================================================

class GeneExpressionDataset(Dataset):
    """PyTorch Dataset for Gene Expression Data"""
    
    def __init__(self, features, labels):
        self.features = torch.FloatTensor(features)
        self.labels = torch.LongTensor(labels)
    
    def __len__(self):
        return len(self.labels)
    
    def __getitem__(self, idx):
        return self.features[idx], self.labels[idx]


def load_and_preprocess_data(data_path=None, labels_path=None):
    """
    Load and preprocess the Gene Expression Cancer RNA-Seq dataset.
    
    Parameters:
    -----------
    data_path : str, optional
        Path to the gene expression data CSV file
    labels_path : str, optional
        Path to the labels CSV file
    
    Returns:
    --------
    X : numpy array
        Preprocessed gene expression features
    y : numpy array
        Encoded labels
    gene_names : list
        List of gene names
    label_encoder : LabelEncoder
        Fitted label encoder
    """
    
    # Try to load from provided paths or download
    if data_path is not None and labels_path is not None:
        print("Loading data from provided paths...")
        data_df = pd.read_csv(data_path, index_col=0)
        labels_df = pd.read_csv(labels_path, index_col=0)
    else:
        print("Generating synthetic data for demonstration...")
        # Generate synthetic data mimicking the real dataset structure
        np.random.seed(SEED)
        
        n_samples = 801
        n_genes = 20531
        
        # Class distribution matching the paper
        class_counts = {'BRCA': 300, 'KIRC': 146, 'COAD': 78, 'LUAD': 141, 'PRAD': 136}
        
        # Generate synthetic gene names
        gene_names = [f'gene_{i}' for i in range(n_genes)]
        
        # Generate synthetic expression data with class-specific patterns
        X_list = []
        y_list = []
        
        for class_name, count in class_counts.items():
            # Base expression + class-specific signal
            base_expr = np.random.randn(count, n_genes) * 2 + 8
            
            # Add class-specific signatures (different genes upregulated per class)
            class_idx = list(class_counts.keys()).index(class_name)
            signature_genes = range(class_idx * 1000, (class_idx + 1) * 1000)
            base_expr[:, signature_genes] += np.random.randn(count, 1000) * 3 + 2
            
            X_list.append(base_expr)
            y_list.extend([class_name] * count)
        
        X = np.vstack(X_list)
        y = np.array(y_list)
        
        # Shuffle
        shuffle_idx = np.random.permutation(n_samples)
        X = X[shuffle_idx]
        y = y[shuffle_idx]
        
        # Encode labels
        label_encoder = LabelEncoder()
        y_encoded = label_encoder.fit_transform(y)
        
        return X, y_encoded, gene_names, label_encoder
    
    # Process real data
    gene_names = list(data_df.columns)
    X = data_df.values
    y = labels_df.values.ravel()
    
    # Encode labels
    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)
    
    return X, y_encoded, gene_names, label_encoder


def preprocess_features(X, variance_threshold=0.1):
    """
    Preprocess gene expression features following the paper's methodology.
    
    Steps:
    1. Log2 transformation
    2. Low-variance filtering
    3. Quantile normalization (simplified)
    4. Z-score standardization
    """
    
    # Log2 transformation (add 1 to handle zeros)
    X_log = np.log2(X + 1)
    
    # Low-variance filtering
    variances = np.var(X_log, axis=0)
    high_var_mask = variances > variance_threshold
    X_filtered = X_log[:, high_var_mask]
    
    print(f"Genes after variance filtering: {X_filtered.shape[1]}")
    
    # Z-score standardization
    scaler = StandardScaler()
    X_standardized = scaler.fit_transform(X_filtered)
    
    return X_standardized, high_var_mask, scaler


# =============================================================================
# MODEL ARCHITECTURE
# =============================================================================

class MultiScaleConvEncoder(nn.Module):
    """
    Multi-Scale Convolutional Encoder with parallel branches for different kernel sizes.
    Captures local gene interactions at multiple scales.
    """
    
    def __init__(self, input_dim, filters_per_branch=128, kernel_sizes=[3, 5, 7]):
        super(MultiScaleConvEncoder, self).__init__()
        
        self.kernel_sizes = kernel_sizes
        self.filters_per_branch = filters_per_branch
        
        # Parallel convolutional branches
        self.conv_branches = nn.ModuleList()
        for k in kernel_sizes:
            branch = nn.Sequential(
                nn.Conv1d(1, filters_per_branch, kernel_size=k, padding=k//2),
                nn.BatchNorm1d(filters_per_branch),
                nn.ReLU(),
                nn.Conv1d(filters_per_branch, filters_per_branch, kernel_size=k, padding=k//2),
                nn.BatchNorm1d(filters_per_branch),
                nn.ReLU(),
            )
            self.conv_branches.append(branch)
        
        # Output dimension after concatenation
        self.output_dim = filters_per_branch * len(kernel_sizes)
        
        # Batch normalization after concatenation
        self.bn_out = nn.BatchNorm1d(self.output_dim)
    
    def forward(self, x):
        """
        Forward pass through multi-scale convolution.
        
        Parameters:
        -----------
        x : torch.Tensor
            Input tensor of shape (batch_size, input_dim)
        
        Returns:
        --------
        torch.Tensor
            Multi-scale features of shape (batch_size, seq_len, output_dim)
        """
        # Add channel dimension: (batch, features) -> (batch, 1, features)
        x = x.unsqueeze(1)
        
        # Process through each branch
        branch_outputs = []
        for branch in self.conv_branches:
            out = branch(x)  # (batch, filters, seq_len)
            branch_outputs.append(out)
        
        # Concatenate along channel dimension
        multi_scale = torch.cat(branch_outputs, dim=1)  # (batch, 3*filters, seq_len)
        
        # Apply batch normalization
        multi_scale = self.bn_out(multi_scale)
        
        # Permute to (batch, seq_len, channels) for transformer
        multi_scale = multi_scale.permute(0, 2, 1)
        
        return multi_scale


class PositionalEncoding(nn.Module):
    """Positional encoding for transformer attention."""
    
    def __init__(self, d_model, max_len=25000, dropout=0.1):
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)
        
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-np.log(10000.0) / d_model))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        
        self.register_buffer('pe', pe)
    
    def forward(self, x):
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)


class TransformerAttentionModule(nn.Module):
    """
    Transformer-based self-attention module for capturing long-range gene dependencies.
    """
    
    def __init__(self, d_model, n_heads=8, n_layers=4, d_ff=512, dropout=0.3):
        super(TransformerAttentionModule, self).__init__()
        
        self.d_model = d_model
        
        # Positional encoding
        self.pos_encoder = PositionalEncoding(d_model, dropout=dropout)
        
        # Transformer encoder layers
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_ff,
            dropout=dropout,
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        
        # Layer normalization
        self.layer_norm = nn.LayerNorm(d_model)
    
    def forward(self, x):
        """
        Forward pass through transformer attention.
        
        Parameters:
        -----------
        x : torch.Tensor
            Input tensor of shape (batch_size, seq_len, d_model)
        
        Returns:
        --------
        torch.Tensor
            Attention-enhanced features of shape (batch_size, seq_len, d_model)
        """
        # Add positional encoding
        x = self.pos_encoder(x)
        
        # Transformer encoding
        x = self.transformer_encoder(x)
        
        # Layer normalization
        x = self.layer_norm(x)
        
        return x


class VariationalAutoencoder(nn.Module):
    """
    Variational Autoencoder module for dimensionality reduction and regularization.
    Learns a probabilistic latent space representation.
    """
    
    def __init__(self, input_dim, hidden_dims=[512, 256], latent_dim=128):
        super(VariationalAutoencoder, self).__init__()
        
        self.latent_dim = latent_dim
        
        # Encoder
        encoder_layers = []
        prev_dim = input_dim
        for h_dim in hidden_dims:
            encoder_layers.extend([
                nn.Linear(prev_dim, h_dim),
                nn.BatchNorm1d(h_dim),
                nn.ReLU(),
                nn.Dropout(0.3)
            ])
            prev_dim = h_dim
        self.encoder = nn.Sequential(*encoder_layers)
        
        # Latent space (mean and log-variance)
        self.fc_mu = nn.Linear(hidden_dims[-1], latent_dim)
        self.fc_logvar = nn.Linear(hidden_dims[-1], latent_dim)
        
        # Decoder
        decoder_layers = []
        prev_dim = latent_dim
        for h_dim in reversed(hidden_dims):
            decoder_layers.extend([
                nn.Linear(prev_dim, h_dim),
                nn.BatchNorm1d(h_dim),
                nn.ReLU(),
                nn.Dropout(0.3)
            ])
            prev_dim = h_dim
        decoder_layers.append(nn.Linear(hidden_dims[0], input_dim))
        self.decoder = nn.Sequential(*decoder_layers)
    
    def encode(self, x):
        """Encode input to latent distribution parameters."""
        h = self.encoder(x)
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        return mu, logvar
    
    def reparameterize(self, mu, logvar):
        """Reparameterization trick for backpropagation."""
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        z = mu + eps * std
        return z
    
    def decode(self, z):
        """Decode latent representation."""
        return self.decoder(z)
    
    def forward(self, x):
        """
        Forward pass through VAE.
        
        Returns:
        --------
        z : torch.Tensor
            Latent representation
        x_recon : torch.Tensor
            Reconstructed input
        mu : torch.Tensor
            Mean of latent distribution
        logvar : torch.Tensor
            Log-variance of latent distribution
        """
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        x_recon = self.decode(z)
        return z, x_recon, mu, logvar


class AttentionGuidedClassifier(nn.Module):
    """
    Attention-guided classifier that dynamically weights latent dimensions.
    """
    
    def __init__(self, latent_dim, num_classes, hidden_dim=256):
        super(AttentionGuidedClassifier, self).__init__()
        
        # Attention mechanism
        self.attention = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, latent_dim),
            nn.Softmax(dim=1)
        )
        
        # Classification layers
        self.classifier = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.BatchNorm1d(hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim // 2, num_classes)
        )
    
    def forward(self, z):
        """
        Forward pass through attention-guided classifier.
        
        Parameters:
        -----------
        z : torch.Tensor
            Latent representation of shape (batch_size, latent_dim)
        
        Returns:
        --------
        logits : torch.Tensor
            Class logits
        attention_weights : torch.Tensor
            Attention weights for interpretability
        """
        # Compute attention weights
        attention_weights = self.attention(z)
        
        # Apply attention
        z_attended = z * attention_weights
        
        # Classification
        logits = self.classifier(z_attended)
        
        return logits, attention_weights


class EXPRNET(nn.Module):
    """
    Complete EXPR-NET architecture combining all modules.
    
    Architecture:
    1. Multi-Scale Convolutional Encoder
    2. Transformer Self-Attention
    3. Variational Autoencoder
    4. Attention-Guided Classifier
    """
    
    def __init__(
        self,
        input_dim,
        num_classes=5,
        conv_filters=128,
        kernel_sizes=[3, 5, 7],
        transformer_layers=4,
        attention_heads=8,
        hidden_dim=384,
        latent_dim=128,
        dropout=0.3
    ):
        super(EXPRNET, self).__init__()
        
        self.input_dim = input_dim
        self.latent_dim = latent_dim
        
        # Multi-scale convolutional encoder
        self.conv_encoder = MultiScaleConvEncoder(
            input_dim=input_dim,
            filters_per_branch=conv_filters,
            kernel_sizes=kernel_sizes
        )
        
        # Transformer attention module
        conv_output_dim = conv_filters * len(kernel_sizes)
        self.transformer = TransformerAttentionModule(
            d_model=conv_output_dim,
            n_heads=attention_heads,
            n_layers=transformer_layers,
            d_ff=hidden_dim * 2,
            dropout=dropout
        )
        
        # Global average pooling to get fixed-size representation
        # This will convert (batch, seq_len, d_model) -> (batch, d_model)
        
        # Variational autoencoder
        self.vae = VariationalAutoencoder(
            input_dim=conv_output_dim,
            hidden_dims=[512, 256],
            latent_dim=latent_dim
        )
        
        # Attention-guided classifier
        self.classifier = AttentionGuidedClassifier(
            latent_dim=latent_dim,
            num_classes=num_classes,
            hidden_dim=256
        )
        
        # Store intermediate activations for Grad-CAM
        self.feature_maps = None
        self.gradients = None
    
    def save_gradient(self, grad):
        """Hook to save gradients for Grad-CAM."""
        self.gradients = grad
    
    def forward(self, x):
        """
        Forward pass through EXPR-NET.
        
        Parameters:
        -----------
        x : torch.Tensor
            Input gene expression of shape (batch_size, input_dim)
        
        Returns:
        --------
        dict with keys:
            'logits': Classification logits
            'z': Latent representation
            'x_recon': VAE reconstruction
            'mu': Latent mean
            'logvar': Latent log-variance
            'attention_weights': Classifier attention weights
        """
        # Multi-scale convolution
        conv_features = self.conv_encoder(x)  # (batch, seq_len, conv_dim)
        
        # Transformer attention
        trans_features = self.transformer(conv_features)  # (batch, seq_len, conv_dim)
        
        # Global average pooling
        pooled_features = trans_features.mean(dim=1)  # (batch, conv_dim)
        
        # Store for Grad-CAM
        self.feature_maps = pooled_features
        if pooled_features.requires_grad:
            pooled_features.register_hook(self.save_gradient)
        
        # VAE encoding
        z, x_recon, mu, logvar = self.vae(pooled_features)
        
        # Attention-guided classification
        logits, attention_weights = self.classifier(z)
        
        return {
            'logits': logits,
            'z': z,
            'x_recon': x_recon,
            'mu': mu,
            'logvar': logvar,
            'attention_weights': attention_weights,
            'pooled_features': pooled_features
        }


# =============================================================================
# LOSS FUNCTIONS
# =============================================================================

class EXPRNETLoss(nn.Module):
    """
    Combined loss function for EXPR-NET training.
    
    L_total = L_cls + λ1 * L_VAE + λ2 * ||θ||^2
    """
    
    def __init__(self, class_weights=None, lambda_vae=0.1, lambda_l2=0.01, 
                 label_smoothing=0.1, beta=1.0):
        super(EXPRNETLoss, self).__init__()
        
        self.lambda_vae = lambda_vae
        self.lambda_l2 = lambda_l2
        self.beta = beta  # KL weight
        
        # Classification loss with label smoothing
        self.cls_loss = nn.CrossEntropyLoss(
            weight=class_weights,
            label_smoothing=label_smoothing
        )
    
    def vae_loss(self, x_recon, x, mu, logvar):
        """
        VAE loss = Reconstruction loss + β * KL divergence
        """
        # Reconstruction loss (MSE)
        recon_loss = F.mse_loss(x_recon, x, reduction='mean')
        
        # KL divergence
        kl_loss = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
        
        return recon_loss + self.beta * kl_loss
    
    def forward(self, outputs, targets, pooled_features, model_params=None):
        """
        Compute total loss.
        
        Parameters:
        -----------
        outputs : dict
            Model outputs containing logits, z, x_recon, mu, logvar
        targets : torch.Tensor
            True class labels
        pooled_features : torch.Tensor
            Pooled features for VAE reconstruction target
        model_params : iterator, optional
            Model parameters for L2 regularization
        """
        # Classification loss
        cls_loss = self.cls_loss(outputs['logits'], targets)
        
        # VAE loss
        vae_loss = self.vae_loss(
            outputs['x_recon'],
            pooled_features,
            outputs['mu'],
            outputs['logvar']
        )
        
        # Total loss
        total_loss = cls_loss + self.lambda_vae * vae_loss
        
        return total_loss, cls_loss, vae_loss


# =============================================================================
# GRAD-CAM EXPLAINABILITY
# =============================================================================

class GradCAM:
    """
    Gradient-weighted Class Activation Mapping for gene importance analysis.
    """
    
    def __init__(self, model):
        self.model = model
        self.model.eval()
    
    def compute_importance(self, x, target_class=None):
        """
        Compute gene importance scores using Grad-CAM.
        
        Parameters:
        -----------
        x : torch.Tensor
            Input gene expression
        target_class : int, optional
            Target class for explanation. If None, uses predicted class.
        
        Returns:
        --------
        importance_scores : numpy array
            Gene importance scores
        """
        self.model.eval()
        x = x.clone().requires_grad_(True)
        
        # Forward pass
        outputs = self.model(x)
        logits = outputs['logits']
        
        # Get target class
        if target_class is None:
            target_class = logits.argmax(dim=1)
        
        # Backward pass
        self.model.zero_grad()
        one_hot = torch.zeros_like(logits)
        one_hot.scatter_(1, target_class.unsqueeze(1), 1)
        logits.backward(gradient=one_hot, retain_graph=True)
        
        # Get gradients and feature maps
        gradients = self.model.gradients
        feature_maps = self.model.feature_maps
        
        # Compute importance weights
        weights = gradients.mean(dim=0, keepdim=True)
        
        # Compute importance map
        importance = (weights * feature_maps).sum(dim=1)
        importance = F.relu(importance)
        
        return importance.detach().cpu().numpy()


# =============================================================================
# TRAINING FUNCTIONS
# =============================================================================

def train_epoch(model, train_loader, optimizer, criterion, device):
    """Train for one epoch."""
    model.train()
    total_loss = 0
    total_cls_loss = 0
    total_vae_loss = 0
    correct = 0
    total = 0
    
    for batch_idx, (data, targets) in enumerate(train_loader):
        data, targets = data.to(device), targets.to(device)
        
        optimizer.zero_grad()
        
        # Forward pass
        outputs = model(data)
        
        # Compute loss
        loss, cls_loss, vae_loss = criterion(
            outputs, targets, outputs['pooled_features']
        )
        
        # Backward pass
        loss.backward()
        
        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        
        optimizer.step()
        
        # Statistics
        total_loss += loss.item()
        total_cls_loss += cls_loss.item()
        total_vae_loss += vae_loss.item()
        
        _, predicted = outputs['logits'].max(1)
        total += targets.size(0)
        correct += predicted.eq(targets).sum().item()
    
    avg_loss = total_loss / len(train_loader)
    avg_cls_loss = total_cls_loss / len(train_loader)
    avg_vae_loss = total_vae_loss / len(train_loader)
    accuracy = 100. * correct / total
    
    return avg_loss, avg_cls_loss, avg_vae_loss, accuracy


def validate(model, val_loader, criterion, device):
    """Validate the model."""
    model.eval()
    total_loss = 0
    correct = 0
    total = 0
    all_preds = []
    all_targets = []
    all_probs = []
    
    with torch.no_grad():
        for data, targets in val_loader:
            data, targets = data.to(device), targets.to(device)
            
            outputs = model(data)
            loss, _, _ = criterion(outputs, targets, outputs['pooled_features'])
            
            total_loss += loss.item()
            
            probs = F.softmax(outputs['logits'], dim=1)
            _, predicted = outputs['logits'].max(1)
            
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()
            
            all_preds.extend(predicted.cpu().numpy())
            all_targets.extend(targets.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())
    
    avg_loss = total_loss / len(val_loader)
    accuracy = 100. * correct / total
    
    return avg_loss, accuracy, np.array(all_preds), np.array(all_targets), np.array(all_probs)


def train_model(
    model,
    train_loader,
    val_loader,
    criterion,
    optimizer,
    scheduler,
    device,
    num_epochs=150,
    patience=15,
    save_path='best_model.pth'
):
    """
    Complete training loop with early stopping.
    """
    best_val_loss = float('inf')
    best_val_acc = 0
    patience_counter = 0
    
    history = {
        'train_loss': [], 'train_acc': [],
        'val_loss': [], 'val_acc': [],
        'train_cls_loss': [], 'train_vae_loss': []
    }
    
    for epoch in range(num_epochs):
        # Training
        train_loss, cls_loss, vae_loss, train_acc = train_epoch(
            model, train_loader, optimizer, criterion, device
        )
        
        # Validation
        val_loss, val_acc, _, _, _ = validate(model, val_loader, criterion, device)
        
        # Update scheduler
        scheduler.step()
        
        # Save history
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)
        history['train_cls_loss'].append(cls_loss)
        history['train_vae_loss'].append(vae_loss)
        
        # Print progress
        if (epoch + 1) % 10 == 0 or epoch == 0:
            print(f'Epoch [{epoch+1}/{num_epochs}] '
                  f'Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}% | '
                  f'Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%')
        
        # Early stopping check
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_val_acc = val_acc
            patience_counter = 0
            torch.save(model.state_dict(), save_path)
        else:
            patience_counter += 1
        
        if patience_counter >= patience:
            print(f'\nEarly stopping triggered at epoch {epoch+1}')
            print(f'Best Validation Loss: {best_val_loss:.4f}, Best Validation Acc: {best_val_acc:.2f}%')
            break
    
    # Load best model
    model.load_state_dict(torch.load(save_path))
    
    return model, history


# =============================================================================
# EVALUATION AND VISUALIZATION
# =============================================================================

def compute_metrics(y_true, y_pred, y_prob, class_names):
    """Compute comprehensive evaluation metrics."""
    
    # Basic metrics
    accuracy = accuracy_score(y_true, y_pred) * 100
    precision = precision_score(y_true, y_pred, average='macro') * 100
    recall = recall_score(y_true, y_pred, average='macro') * 100
    f1 = f1_score(y_true, y_pred, average='macro') * 100
    mcc = matthews_corrcoef(y_true, y_pred)
    balanced_acc = balanced_accuracy_score(y_true, y_pred) * 100
    
    # Per-class metrics
    per_class_report = classification_report(
        y_true, y_pred, target_names=class_names, output_dict=True
    )
    
    # Specificity (one-vs-rest)
    cm = confusion_matrix(y_true, y_pred)
    specificity_list = []
    for i in range(len(class_names)):
        tn = np.sum(cm) - np.sum(cm[i, :]) - np.sum(cm[:, i]) + cm[i, i]
        fp = np.sum(cm[:, i]) - cm[i, i]
        specificity_list.append(tn / (tn + fp) if (tn + fp) > 0 else 0)
    specificity = np.mean(specificity_list) * 100
    
    # AUC (one-vs-rest)
    auc_scores = []
    for i in range(len(class_names)):
        y_true_binary = (y_true == i).astype(int)
        y_prob_class = y_prob[:, i]
        fpr, tpr, _ = roc_curve(y_true_binary, y_prob_class)
        auc_scores.append(auc(fpr, tpr))
    macro_auc = np.mean(auc_scores)
    
    metrics = {
        'accuracy': accuracy,
        'sensitivity': recall,
        'specificity': specificity,
        'precision': precision,
        'f1_score': f1,
        'mcc': mcc,
        'balanced_accuracy': balanced_acc,
        'macro_auc': macro_auc,
        'per_class': per_class_report,
        'auc_per_class': dict(zip(class_names, auc_scores))
    }
    
    return metrics


def plot_training_curves(history, save_path='training_curves.png'):
    """Plot training and validation curves."""
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Loss curves
    axes[0].plot(history['train_loss'], label='Training Loss', color='blue')
    axes[0].plot(history['val_loss'], label='Validation Loss', color='red')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].set_title('(a) Training and Validation Loss')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Accuracy curves
    axes[1].plot(history['train_acc'], label='Training Accuracy', color='blue')
    axes[1].plot(history['val_acc'], label='Validation Accuracy', color='red')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Accuracy (%)')
    axes[1].set_title('(b) Training and Validation Accuracy')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Training curves saved to {save_path}")


def plot_confusion_matrix(y_true, y_pred, class_names, save_path='confusion_matrix.png'):
    """Plot confusion matrix."""
    
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(
        cm, annot=True, fmt='d', cmap='Blues',
        xticklabels=class_names, yticklabels=class_names
    )
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')
    plt.title('Confusion Matrix - EXPR-NET Classification\n(5-Fold Cross-Validation)')
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Confusion matrix saved to {save_path}")


def plot_roc_curves(y_true, y_prob, class_names, save_path='roc_curves.png'):
    """Plot ROC curves for all classes."""
    
    plt.figure(figsize=(10, 8))
    
    colors = plt.cm.Set1(np.linspace(0, 1, len(class_names)))
    
    for i, (class_name, color) in enumerate(zip(class_names, colors)):
        y_true_binary = (y_true == i).astype(int)
        y_prob_class = y_prob[:, i]
        
        fpr, tpr, _ = roc_curve(y_true_binary, y_prob_class)
        roc_auc = auc(fpr, tpr)
        
        plt.plot(fpr, tpr, color=color, lw=2,
                 label=f'{class_name} (AUC = {roc_auc:.4f})')
    
    plt.plot([0, 1], [0, 1], 'k--', lw=1, label='Random Classifier')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate (1 - Specificity)')
    plt.ylabel('True Positive Rate (Sensitivity)')
    plt.title('ROC Curves for Five Cancer Types Classification')
    plt.legend(loc='lower right')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"ROC curves saved to {save_path}")


def plot_attention_heatmap(attention_weights, class_names, save_path='attention_heatmap.png'):
    """Plot attention weight heatmap across latent dimensions."""
    
    plt.figure(figsize=(14, 6))
    sns.heatmap(
        attention_weights, cmap='YlOrRd',
        xticklabels=False, yticklabels=class_names
    )
    plt.xlabel('Latent Dimension Index')
    plt.ylabel('Cancer Type')
    plt.title('Attention Weight Distribution Across 128 Latent Dimensions')
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Attention heatmap saved to {save_path}")


def plot_tsne_latent_space(z_all, y_all, class_names, save_path='tsne_latent.png'):
    """Visualize latent space using t-SNE."""
    from sklearn.manifold import TSNE
    
    print("Computing t-SNE projection...")
    tsne = TSNE(n_components=2, random_state=SEED, perplexity=30)
    z_2d = tsne.fit_transform(z_all)
    
    plt.figure(figsize=(10, 8))
    colors = plt.cm.Set1(np.linspace(0, 1, len(class_names)))
    
    for i, (class_name, color) in enumerate(zip(class_names, colors)):
        mask = y_all == i
        plt.scatter(z_2d[mask, 0], z_2d[mask, 1], c=[color], 
                    label=f'{class_name} (n={mask.sum()})', alpha=0.7, s=50)
    
    plt.xlabel('t-SNE Dimension 1')
    plt.ylabel('t-SNE Dimension 2')
    plt.title('t-SNE Visualization of VAE Latent Space (128-dim → 2-dim)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"t-SNE visualization saved to {save_path}")


# =============================================================================
# CROSS-VALIDATION
# =============================================================================

def run_cross_validation(X, y, class_names, n_splits=5):
    """
    Run stratified k-fold cross-validation.
    """
    print(f"\n{'='*60}")
    print(f"Running {n_splits}-Fold Stratified Cross-Validation")
    print(f"{'='*60}")
    
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
    
    all_preds = []
    all_targets = []
    all_probs = []
    all_z = []
    all_attention = []
    fold_metrics = []
    
    for fold, (train_idx, val_idx) in enumerate(skf.split(X, y)):
        print(f"\n--- Fold {fold + 1}/{n_splits} ---")
        
        # Split data
        X_train, X_val = X[train_idx], X[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]
        
        # Compute class weights for this fold
        class_counts = np.bincount(y_train)
        class_weights = torch.FloatTensor(
            len(y_train) / (len(class_counts) * class_counts)
        ).to(device)
        
        # Create datasets and loaders
        train_dataset = GeneExpressionDataset(X_train, y_train)
        val_dataset = GeneExpressionDataset(X_val, y_val)
        
        # Weighted sampler for class imbalance
        sample_weights = class_weights[y_train].cpu().numpy()
        sampler = WeightedRandomSampler(
            weights=sample_weights,
            num_samples=len(sample_weights),
            replacement=True
        )
        
        train_loader = DataLoader(
            train_dataset, batch_size=32, sampler=sampler, num_workers=0
        )
        val_loader = DataLoader(
            val_dataset, batch_size=32, shuffle=False, num_workers=0
        )
        
        # Initialize model
        model = EXPRNET(
            input_dim=X.shape[1],
            num_classes=len(class_names),
            conv_filters=128,
            kernel_sizes=[3, 5, 7],
            transformer_layers=4,
            attention_heads=8,
            hidden_dim=384,
            latent_dim=128,
            dropout=0.3
        ).to(device)
        
        # Loss function
        criterion = EXPRNETLoss(
            class_weights=class_weights,
            lambda_vae=0.1,
            lambda_l2=0.01,
            label_smoothing=0.1
        )
        
        # Optimizer
        optimizer = AdamW(
            model.parameters(),
            lr=1e-4,
            weight_decay=1e-5
        )
        
        # Scheduler
        scheduler = CosineAnnealingLR(optimizer, T_max=150, eta_min=1e-6)
        
        # Train
        model, history = train_model(
            model, train_loader, val_loader, criterion,
            optimizer, scheduler, device,
            num_epochs=150, patience=15,
            save_path=f'model_fold_{fold+1}.pth'
        )
        
        # Evaluate
        val_loss, val_acc, preds, targets, probs = validate(
            model, val_loader, criterion, device
        )
        
        # Collect latent representations and attention weights
        model.eval()
        with torch.no_grad():
            for data, label in val_loader:
                data = data.to(device)
                outputs = model(data)
                all_z.extend(outputs['z'].cpu().numpy())
                all_attention.extend(outputs['attention_weights'].cpu().numpy())
        
        all_preds.extend(preds)
        all_targets.extend(targets)
        all_probs.extend(probs)
        
        # Compute fold metrics
        fold_metric = compute_metrics(targets, preds, probs, class_names)
        fold_metrics.append(fold_metric)
        
        print(f"Fold {fold + 1} - Accuracy: {fold_metric['accuracy']:.2f}%, "
              f"F1: {fold_metric['f1_score']:.2f}%, MCC: {fold_metric['mcc']:.4f}")
    
    # Convert to numpy arrays
    all_preds = np.array(all_preds)
    all_targets = np.array(all_targets)
    all_probs = np.array(all_probs)
    all_z = np.array(all_z)
    all_attention = np.array(all_attention)
    
    # Overall metrics
    overall_metrics = compute_metrics(all_targets, all_preds, all_probs, class_names)
    
    return {
        'predictions': all_preds,
        'targets': all_targets,
        'probabilities': all_probs,
        'latent_vectors': all_z,
        'attention_weights': all_attention,
        'fold_metrics': fold_metrics,
        'overall_metrics': overall_metrics
    }


# =============================================================================
# MAIN EXECUTION
# =============================================================================

def main():
    """Main function to run the complete EXPR-NET pipeline."""
    
    print("="*60)
    print("EXPR-NET: Deep Learning for Gene Expression Cancer Classification")
    print("="*60)
    
    # Define class names
    class_names = ['BRCA', 'KIRC', 'COAD', 'LUAD', 'PRAD']
    
    # Load data (using synthetic data for demonstration)
    print("\n[1/6] Loading and preprocessing data...")
    X, y, gene_names, label_encoder = load_and_preprocess_data()
    
    # Preprocess features
    X_processed, var_mask, scaler = preprocess_features(X)
    
    print(f"Data shape: {X_processed.shape}")
    print(f"Class distribution: {dict(zip(class_names, np.bincount(y)))}")
    
    # Run cross-validation
    print("\n[2/6] Running cross-validation...")
    results = run_cross_validation(X_processed, y, class_names, n_splits=5)
    
    # Print overall results
    print("\n" + "="*60)
    print("OVERALL RESULTS (5-Fold Cross-Validation)")
    print("="*60)
    metrics = results['overall_metrics']
    print(f"Accuracy:     {metrics['accuracy']:.2f}%")
    print(f"Sensitivity:  {metrics['sensitivity']:.2f}%")
    print(f"Specificity:  {metrics['specificity']:.2f}%")
    print(f"Precision:    {metrics['precision']:.2f}%")
    print(f"F1-Score:     {metrics['f1_score']:.2f}%")
    print(f"MCC:          {metrics['mcc']:.4f}")
    print(f"Macro AUC:    {metrics['macro_auc']:.4f}")
    
    # Per-class results
    print("\n--- Per-Class Performance ---")
    for class_name in class_names:
        class_metrics = metrics['per_class'][class_name]
        print(f"{class_name}: Precision={class_metrics['precision']*100:.2f}%, "
              f"Recall={class_metrics['recall']*100:.2f}%, "
              f"F1={class_metrics['f1-score']*100:.2f}%")
    
    # Generate visualizations
    print("\n[3/6] Generating visualizations...")
    
    # Confusion matrix
    plot_confusion_matrix(
        results['targets'], results['predictions'],
        class_names, 'confusion_matrix.png'
    )
    
    # ROC curves
    plot_roc_curves(
        results['targets'], results['probabilities'],
        class_names, 'roc_curves.png'
    )
    
    # t-SNE visualization
    print("\n[4/6] Computing t-SNE visualization...")
    plot_tsne_latent_space(
        results['latent_vectors'], results['targets'],
        class_names, 'tsne_latent.png'
    )
    
    # Attention heatmap
    print("\n[5/6] Generating attention heatmap...")
    # Average attention weights per class
    attention_per_class = []
    for i, class_name in enumerate(class_names):
        mask = results['targets'] == i
        avg_attention = results['attention_weights'][mask].mean(axis=0)
        attention_per_class.append(avg_attention)
    attention_matrix = np.array(attention_per_class)
    plot_attention_heatmap(attention_matrix, class_names, 'attention_heatmap.png')
    
    # Save results
    print("\n[6/6] Saving results...")
    results_df = pd.DataFrame({
        'Metric': ['Accuracy', 'Sensitivity', 'Specificity', 'Precision', 
                   'F1-Score', 'MCC', 'Macro AUC'],
        'Value': [
            f"{metrics['accuracy']:.2f}%",
            f"{metrics['sensitivity']:.2f}%",
            f"{metrics['specificity']:.2f}%",
            f"{metrics['precision']:.2f}%",
            f"{metrics['f1_score']:.2f}%",
            f"{metrics['mcc']:.4f}",
            f"{metrics['macro_auc']:.4f}"
        ]
    })
    results_df.to_csv('expr_net_results.csv', index=False)
    
    print("\n" + "="*60)
    print("EXPR-NET Training Complete!")
    print("="*60)
    print("\nGenerated files:")
    print("  - confusion_matrix.png")
    print("  - roc_curves.png")
    print("  - tsne_latent.png")
    print("  - attention_heatmap.png")
    print("  - expr_net_results.csv")
    print("  - model_fold_*.pth (trained models)")
    
    return results, metrics


if __name__ == "__main__":
    results, metrics = main()
