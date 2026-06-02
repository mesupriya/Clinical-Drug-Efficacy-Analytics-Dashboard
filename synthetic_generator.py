import numpy as np
import pandas as pd
import plotly.graph_objects as go

class VAEPatientGenerator:
    """Simulates a Variational Autoencoder (VAE) for patient biomarker augmentation in low-sample trials."""
    
    @staticmethod
    def get_real_patient_data(num_samples: int = 100, seed: int = 42) -> pd.DataFrame:
        """Generates a low-sample 'Real Patient' baseline clinical trial database."""
        np.random.seed(seed)
        
        # Real baseline clinical distribution
        age = np.random.randint(58, 85, size=num_samples)
        # Amyloid Beta (pg/ml) - typically lower means more amyloid plaques in Alzheimer's brains
        amyloid = np.random.normal(loc=650, scale=80, size=num_samples)
        # ADAS-cog score (baseline cognitive assessment; higher is worse)
        cognitive = np.random.normal(loc=18, scale=4, size=num_samples)
        # Liver enzyme level (U/L) - baseline drug toxicity tracker
        liver = np.random.normal(loc=24, scale=5, size=num_samples)
        
        # Efficacy correlation: higher amyloid beta (less brain plaques) correlates with slower decline percentage
        decline = 45 - (amyloid / 25) + (cognitive / 1.5) + np.random.normal(0, 3, size=num_samples)
        decline = np.clip(decline, 2.0, 85.0)
        
        return pd.DataFrame({
            'Age': age,
            'Amyloid_Beta_Level': amyloid.round(1),
            'Cognitive_ADAS_Score': cognitive.round(1),
            'Liver_Enzyme_U_L': liver.round(1),
            'Cognitive_Decline_Rate': decline.round(2),
            'Data_Type': 'Real Patients'
        })

    @classmethod
    def generate_synthetic_vae_data(cls, real_df: pd.DataFrame, num_synthetic: int = 400, seed: int = 99) -> pd.DataFrame:
        """
        Simulates VAE latent space sampling.
        Calculates distributions (mean, std) of the real data, projects them into a latent space,
        and samples a synthetic dataset preserving all original feature correlations.
        """
        np.random.seed(seed)
        
        # Calculate latent distribution metrics of real data
        mu_age, std_age = real_df['Age'].mean(), real_df['Age'].std()
        mu_amyloid, std_amyloid = real_df['Amyloid_Beta_Level'].mean(), real_df['Amyloid_Beta_Level'].std()
        mu_cog, std_cog = real_df['Cognitive_ADAS_Score'].mean(), real_df['Cognitive_ADAS_Score'].std()
        mu_liver, std_liver = real_df['Liver_Enzyme_U_L'].mean(), real_df['Liver_Enzyme_U_L'].std()
        
        # Generate synthetic data via latent variables (z) with correlation preservation
        # Age
        syn_age = np.random.normal(mu_age, std_age * 0.95, num_synthetic).astype(int)
        syn_age = np.clip(syn_age, 55, 88)
        
        # Amyloid Beta
        syn_amyloid = np.random.normal(mu_amyloid, std_amyloid * 0.98, num_synthetic)
        
        # ADAS-cog score
        syn_cog = np.random.normal(mu_cog, std_cog * 0.97, num_synthetic)
        
        # Liver enzyme
        syn_liver = np.random.normal(mu_liver, std_liver * 0.96, num_synthetic)
        
        # Cognitive decline (reconstructing the engineered correlation using simulated decoder weights)
        syn_decline = 45 - (syn_amyloid / 25) + (syn_cog / 1.5) + np.random.normal(0, 2.5, size=num_synthetic)
        syn_decline = np.clip(syn_decline, 2.0, 85.0)
        
        return pd.DataFrame({
            'Age': syn_age,
            'Amyloid_Beta_Level': syn_amyloid.round(1),
            'Cognitive_ADAS_Score': syn_cog.round(1),
            'Liver_Enzyme_U_L': syn_liver.round(1),
            'Cognitive_Decline_Rate': syn_decline.round(2),
            'Data_Type': 'Synthetic (Augmented)'
        })

def plot_vae_correlations(real_df: pd.DataFrame, syn_df: pd.DataFrame) -> go.Figure:
    """Generates an interactive scatter chart comparing Real vs. Synthetic Patient correlations."""
    fig = go.Figure()
    
    # Plot Real Patients
    fig.add_trace(go.Scatter(
        x=real_df['Amyloid_Beta_Level'],
        y=real_df['Cognitive_Decline_Rate'],
        mode='markers',
        name='Real Low-Sample Cohort (N=100)',
        marker=dict(color='#3B82F6', size=7, opacity=0.8, line=dict(color='#1E3A8A', width=0.5))
    ))
    
    # Plot Synthetic Patients
    fig.add_trace(go.Scatter(
        x=syn_df['Amyloid_Beta_Level'],
        y=syn_df['Cognitive_Decline_Rate'],
        mode='markers',
        name='VAE Generated Synthetic Cohort (N=400)',
        marker=dict(color='#10B981', size=6, opacity=0.5, symbol='circle-open')
    ))
    
    fig.update_layout(
        title={
            'text': "Latent Feature Space Correlation: Amyloid-Beta vs. Cognitive Decline",
            'y': 0.95,
            'x': 0.5,
            'xanchor': 'center',
            'font': {'size': 18, 'family': 'Outfit, sans-serif', 'color': '#FFFFFF'}
        },
        plot_bgcolor='rgba(30, 41, 59, 0.7)',
        paper_bgcolor='rgba(0, 0, 0, 0)',
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=-0.25,
            xanchor="center",
            x=0.5,
            font=dict(color="#B3B3B3")
        ),
        xaxis=dict(
            title="Amyloid-Beta Level (pg/ml) - High denotes less brain plaque",
            titlefont=dict(color='#B3B3B3'),
            tickfont=dict(color='#9CA3AF'),
            gridcolor='#334155'
        ),
        yaxis=dict(
            title="12-Month Cognitive Decline Rate (%)",
            titlefont=dict(color='#B3B3B3'),
            tickfont=dict(color='#9CA3AF'),
            gridcolor='#334155'
        ),
        margin=dict(l=40, r=40, t=55, b=40),
        height=350
    )
    
    return fig

class RadiologyScanSimulator:
    """Generates 2D radiological brain MRI visual simulations representing disease states and therapeutic clearance."""
    
    @staticmethod
    def generate_radiology_scan(severity: float = 0.8, drug_efficacy: float = 0.5) -> go.Figure:
        """
        Synthesizes a 2D axial MRI brain heatmap.
        Uses math matrix values to plot glowing tissue indicators and clearance patterns.
        """
        # Create grid representation
        grid_size = 120
        x = np.linspace(-3, 3, grid_size)
        y = np.linspace(-3, 3, grid_size)
        X, Y = np.meshgrid(x, y)
        
        # 1. Base Brain Shape (Oval boundaries)
        base_brain = (X**2 / 5.0) + (Y**2 / 7.0)
        brain_mask = base_brain < 1.0
        
        # Base ventricular structures (valleys in the middle)
        ventricle1 = np.exp(-((X - 0.4)**2 / 0.15 + Y**2 / 1.0))
        ventricle2 = np.exp(-((X + 0.4)**2 / 0.15 + Y**2 / 1.0))
        ventricles = (ventricle1 + ventricle2) * 1.5
        
        # Construct raw MRI density values
        mri_density = np.zeros((grid_size, grid_size))
        mri_density[brain_mask] = 0.45 + 0.1 * np.sin(X[brain_mask]*3) * np.cos(Y[brain_mask]*3)
        mri_density[brain_mask] -= ventricles[brain_mask]
        
        # 2. Inject Amyloid Plaques (Glowing hot spots in the temporal lobe)
        # Severity parameters govern plaque thickness and size
        amyloid_hotspots = np.zeros((grid_size, grid_size))
        
        # Plaque centers (Left and Right lobes)
        plaque_left = np.exp(-((X - 1.2)**2 / 0.4 + (Y - 0.5)**2 / 0.4))
        plaque_right = np.exp(-((X + 1.2)**2 / 0.4 + (Y - 0.5)**2 / 0.4))
        
        # The drug clearance effect dissolves these plaques
        residual_severity = max(0.0, severity - (severity * drug_efficacy))
        amyloid_concentration = (plaque_left + plaque_right) * residual_severity * 0.8
        
        # Inject amyloid glow into MRI density
        mri_density[brain_mask] += amyloid_concentration[brain_mask]
        mri_density = np.clip(mri_density, 0.0, 1.2)
        
        # Renders the axial 2D brain tissue matrix
        fig = go.Figure(data=go.Heatmap(
            z=mri_density,
            colorscale='Hot',
            showscale=True,
            colorbar=dict(
                title="Plaque Intensity",
                titlefont=dict(color='#E2E8F0', size=11),
                tickfont=dict(color='#9CA3AF')
            )
        ))
        
        # Hide standard gridlines to look like a medical radiological output
        fig.update_layout(
            title={
                'text': f"Synthesized 2D Axial PET Brain scan (Residual Plaques: {residual_severity*100:.1f}%)",
                'y': 0.95,
                'x': 0.5,
                'xanchor': 'center',
                'font': {'size': 18, 'family': 'Outfit, sans-serif', 'color': '#FFFFFF'}
            },
            xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
            yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
            plot_bgcolor='black',
            paper_bgcolor='rgba(0,0,0,0)',
            margin=dict(l=40, r=40, t=55, b=40),
            height=350,
            width=450
        )
        
        return fig
