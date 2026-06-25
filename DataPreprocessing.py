# preprocessing mnist data for Autoencoder
import idx2numpy
import numpy as np
import torch
from torch.utils.data import TensorDataset, DataLoader



# read files
def read_file(
    file_path : str
) -> np.ndarray :
    
    data = idx2numpy.convert_from_file(
        file = file_path
    ) 

    return data

def create_tensor_dataset(
    input_file : str,
    target_file : str
) -> TensorDataset :
    
    input_data = read_file(
        file_path = input_file
    ) / 255.0

    target_data = read_file(
        file_path = target_file
    )

    input_tensor = torch.from_numpy(
        input_data
    )

    target_tensor = torch.from_numpy(
        target_data
    )

    tensor_dataset = TensorDataset(
        input_tensor, target_tensor
    )

    return tensor_dataset

def create_dataloader(
    dataset : TensorDataset
) -> DataLoader :
    
    dataloader = DataLoader(
        dataset = dataset,
        shuffle = True,
        batch_size = 256
    )

    return dataloader

if __name__ == "__main__" :

    data = read_file(
        file_path = "./archive/t10k-images.idx3-ubyte"
    )

