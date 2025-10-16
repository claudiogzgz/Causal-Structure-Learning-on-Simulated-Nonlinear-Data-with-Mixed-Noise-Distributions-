#The code:
#	•	Splits latent features per mixture in LatentFeatureExtractor
#	•	Uses separate mean and kernel modules per mixture in Exact_GPRegressionModel
#	•	Returns a list of MultivariateNormal components from the forward pass
# Gaussian Processes and PyTorch
import torch
import gpytorch
from gpytorch.means import LinearMean
from gpytorch.kernels import RBFKernel,ScaleKernel
from gpytorch.distributions import MultivariateNormal
class LatentFeatureExtractor(torch.nn.Module):
    def __init__(self, 
                 input_dim:int,
                 latent_dimension:int,
                 num_mixtures:int,
                 num_layers:int,
                 dropout_rate:float,
                 skip_connections:bool,
                 normalize_latent_outputs:bool):

        super(LatentFeatureExtractor, self).__init__()
        self.input_dim=input_dim
        self.num_layers=num_layers
        self.dropout_rate=dropout_rate
        self.skip_connections=skip_connections
        self.normalize_latent_outputs=normalize_latent_outputs

        self.latent_dimension=latent_dimension
        self.num_mixtures=num_mixtures
        self.latent_output_dim=num_mixtures*latent_dimension

        self.latent_layers=torch.nn.ModuleList([
            torch.nn.Linear(input_dim, self.latent_output_dim) if nr_layer==0 
            else torch.nn.Linear(self.latent_output_dim, self.latent_output_dim) 
            for nr_layer in range(0, self.num_layers+1)
        ])

        if self.normalize_latent_outputs:
            self.norm_latent_layers=torch.nn.ModuleList([
                torch.nn.LayerNorm(self.latent_output_dim) 
                for _ in range(0, self.num_layers+1)
            ])

    def forward(self,x):
        for nr_layer in range(0, self.num_layers+1):
            latent_output = (
                self.latent_layers[nr_layer](x) if nr_layer == 0 
                else self.latent_layers[nr_layer](previous_latent_output)
            )

            if nr_layer != self.num_layers:
                latent_output = torch.nn.ReLU()(latent_output)
                if self.dropout_rate != 0.0:
                    latent_output = torch.nn.Dropout(self.dropout_rate)(latent_output)
                if nr_layer != 0 and self.skip_connections:
                    latent_output = latent_output + previous_latent_output

            if self.normalize_latent_outputs:
                latent_output = self.norm_latent_layers[nr_layer](latent_output)

            previous_latent_output = latent_output

        if self.num_mixtures > 1:
            return torch.chunk(latent_output, chunks=self.num_mixtures, dim=-1)
        else:
            return latent_output


class Exact_GPRegressionModel(gpytorch.models.ExactGP):
    def __init__(self, train_x, 
                 likelihood, kernel_type,
                 latent_dimension, num_mixtures, num_layers,
                 dropout_rate, skip_connections, normalize_latent_outputs):

        super(Exact_GPRegressionModel, self).__init__(None, None, likelihood)
        self.num_mixtures = num_mixtures

        self.feature_extractor = LatentFeatureExtractor(
            input_dim=train_x.shape[-1],
            latent_dimension=latent_dimension,
            num_mixtures=self.num_mixtures,
            dropout_rate=dropout_rate,
            num_layers=num_layers,
            skip_connections=skip_connections,
            normalize_latent_outputs=normalize_latent_outputs
        )

        if self.num_mixtures > 1:
            self.mean_modules = torch.nn.ModuleList([
                gpytorch.means.LinearMean(input_size=latent_dimension) 
                for _ in range(self.num_mixtures)
            ])
            self.covar_modules = torch.nn.ModuleList([
                self.get_kernel(kernel_type=kernel_type, latent_dimension=latent_dimension) 
                for _ in range(self.num_mixtures)
            ])
        else:
            self.mean_module = gpytorch.means.LinearMean(input_size=latent_dimension)
            self.covar_module = self.get_kernel(kernel_type=kernel_type, latent_dimension=latent_dimension)

    def get_kernel(self, kernel_type, latent_dimension):
        if isinstance(kernel_type, str):
            covar_module = (
                gpytorch.kernels.RBFKernel(ard_num_dims=latent_dimension) if kernel_type == 'RBF' else
                gpytorch.kernels.MaternKernel(ard_num_dims=latent_dimension) if kernel_type == 'Matern' else
                gpytorch.kernels.SpectralMixtureKernel(ard_num_dims=latent_dimension, num_mixtures=1) if kernel_type == 'Spectral' else
                gpytorch.kernels.LinearKernel(ard_num_dims=latent_dimension)
            )
        else:
            for idx, kt in enumerate(kernel_type):
                if idx == 0:
                    covar_module = self.get_kernel(kt, latent_dimension)
                else:
                    covar_module += self.get_kernel(kt, latent_dimension)
        return ScaleKernel(covar_module)

    def forward(self, x):
        projected_x = self.feature_extractor(x)

        if self.num_mixtures > 1:
            mvns = []
            for i in range(self.num_mixtures):
                mean_x = self.mean_modules[i](projected_x[i])
                covar_x = self.covar_modules[i](projected_x[i])
                mvns.append(gpytorch.distributions.MultivariateNormal(mean_x, covar_x))
            # For simplicity, return the list of component GPs; user must handle mixture logic
            return mvns
        else:
            mean_x = self.mean_module(projected_x)
            covar_x = self.covar_module(projected_x)
            return gpytorch.distributions.MultivariateNormal(mean_x, covar_x)
