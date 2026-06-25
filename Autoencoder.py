# implementation of conv2d autoencoder for encoding mnist image
# import required module
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchinfo import summary


class Encoder(
    nn.Module
):
    

    # rewrite base class init method
    def __init__(
        self
    ):
        
        # call base class init
        super( Encoder ,self).__init__()


        # create layers

        # conv2d layers
        self.conv2d_layer_1 = nn.Conv2d(
            in_channels = 1,
            out_channels = 120,
            kernel_size = (3 , 3),
            padding = (1 , 1)
        )

        self.conv2d_layer_2 = nn.Conv2d(
            in_channels = 120,
            out_channels = 80,
            kernel_size = ( 3, 3),
            padding = ( 1, 1)
        )

        self.conv2d_layer_3 = nn.Conv2d(
            in_channels = 80,
            out_channels = 60,
            kernel_size = ( 3, 3),
            padding = ( 1, 1)
        )

        # padding layers
        self.average_pooling_layer = nn.AvgPool2d(
            kernel_size = ( 2, 2)
        )

        self.max_pooling_layer = nn.MaxPool2d(
            kernel_size = ( 2 , 2)
        )

        # normalization layer
        self.batch_normalization_layer_1 = nn.BatchNorm2d(
            num_features = 1
        )

        self.batch_normalization_layer_2 = nn.BatchNorm2d(
            num_features = 120
        )

        self.batch_normalization_layer_3 = nn.BatchNorm2d(
            num_features = 80
        )

        # flatten layer 
        self.flatten_layer = nn.Flatten()

        # multi layer perceptron
        self.linear_layer_1 = nn.Linear(
            in_features = 2940,
            out_features = 480
        )

        self.linear_layer_2 = nn.Linear(
            in_features = 480,
            out_features = 240
        )
        
    # forward method of Encoder for making embedding vector of images
    def forward(
        self,
        input : torch.Tensor
    ) -> torch.Tensor :
        
        # pass through first cnn layer
        x = self.batch_normalization_layer_1.forward( input )
        x = self.conv2d_layer_1.forward( x )
        x = F.mish( x )

        # pass through sencod cnn layer
        x = self.batch_normalization_layer_2.forward( x )
        x = self.conv2d_layer_2.forward( x )
        x = self.average_pooling_layer.forward( x )
        x = F.mish( x )

        # pass through third cnn layer
        x = self.batch_normalization_layer_3.forward( x )
        x = self.conv2d_layer_3.forward( x )
        x = self.max_pooling_layer.forward( x )
        x = F.mish( x )

        x = self.flatten_layer.forward(x)

        x = self.linear_layer_1.forward( x )
        x = torch.relu(x) + torch.tanh( x )

        x = self.linear_layer_2.forward(x)

        x = F.mish(x) - torch.relu(x) + x 

        return x 
    

class Decoder(
    nn.Module
):
    
    # overwrite init method
    def __init__(
        self
    ):
        
        # call base class init
        super( Decoder , self).__init__()

        # define layers

        # linear layers
        self.linear_layer_1 = nn.Linear(
            in_features = 240,
            out_features = 480
        )

        self.linear_layer_2 = nn.Linear(
            in_features = 480,
            out_features = 2940
        )

        # deconvolutional layers
        self.deconvolutional_layer_1 = nn.ConvTranspose2d(
            in_channels = 60,
            out_channels = 80,
            stride = ( 2, 2),
            kernel_size = ( 4, 4),
            padding = ( 1, 1 ),
            dilation = ( 1 , 1)
        )

        self.deconvolutional_layer_2 = nn.ConvTranspose2d(
            in_channels = 80,
            out_channels = 120,
            stride = ( 2, 2),
            kernel_size = ( 4, 4),
            padding = ( 1, 1 ),
            dilation = ( 1 , 1)
        )

        self.deconvolutional_layer_3 = nn.ConvTranspose2d(
            in_channels = 120,
            out_channels = 1 ,
            stride = ( 1 , 1),
            padding = ( 2, 2),
            kernel_size = ( 5 , 5),
            dilation = ( 1, 1)
        )

    
    def forward(
        self,
        input : torch.Tensor
    ) -> torch.Tensor :
        
        # pass
        x = self.linear_layer_1.forward( input )
        x = F.mish( x ) - x

        x = self.linear_layer_2.forward( x )
        x = torch.relu(x) + torch.tanh(x) + x

        # reshape x 
        x = x.reshape( (x.shape[0], 60 , 7 , 7) )

        # pass through deconvolution
        x = self.deconvolutional_layer_1.forward(
            x
        )

        x = torch.sigmoid(x) + x

        x = self.deconvolutional_layer_2.forward(
            x
        )

        x = F.mish(x) + x 

        x = self.deconvolutional_layer_3.forward( x )
        x = torch.sigmoid( x ) + x

        return x

# implementation of AE
class Autoencoder(
    nn.Module
):
    
    def __init__(
        self
    ):
        
        super( Autoencoder , self).__init__()

        self.encoder = Encoder()
        self.decoder = Decoder()

    def forward(
        self,
        input : torch.Tensor
    ) -> torch.Tensor:
        
        emb_vector = self.encoder.forward( input )
        recon = self.decoder.forward( emb_vector )

        return recon
    
    def encode(
        self,
        input : torch.Tensor
    ) -> torch.Tensor :
        
        return self.encoder.forward( input)
    
    def decode(
        self,
        input : torch.Tensor
    ) -> torch.Tensor :
        
        return self.decoder.forward( input )
    
    
if __name__ == "__main__":

    d = Decoder()
    data = torch.randn(
        size = ( 1 , 240)
    )

    print( d.forward(data).shape )