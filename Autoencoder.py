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

        return x 
    


if __name__ == "__main__":

    e = Encoder()
    data = torch.randn(
        size = ( 1 , 1 , 28 , 28)
    )

    print( summary(e)  )