from extension import add
import torch

def add_test():
    tensor_a = torch.rand(10000, dtype=torch.float32, device='cuda')
    tensor_b = torch.rand(10000, dtype=torch.float32, device='cuda')
    torch_ans = torch.add(tensor_a, tensor_b)
    opt_ans = add(tensor_a, tensor_b)
    # assert torch_ans == opt_ans
    mask = torch_ans == opt_ans
    print(torch.sum(mask))
    print(torch_ans[0:10])
    print(opt_ans[0:10])
    
if __name__ == '__main__':
    add_test()
    