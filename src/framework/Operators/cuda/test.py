from extension import add
import torch

def add_test():
    tensor_a = torch.rand(10000, dtype=torch.float32)
    tensor_b = torch.rand(10000, dtype=torch.float32)
    torch_ans = torch.add(tensor_a, tensor_b)
    opt_ans = add(tensor_a, tensor_b)
    assert torch_ans == opt_ans
    
if __name__ == '__main__':
    add_test()
    