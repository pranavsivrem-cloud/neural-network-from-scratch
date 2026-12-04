x=float(input("Enter input"))
w1=float(input("Enter weight 1"))
w2=float(input("Enter weight 2"))
target=float(input("Enter the target"))
lr=float(input("Enter the learning rate"))
for epoch in range(200):
    #forward propgation
    h=x*w1
    y=h*w2
    #loss calaculation
    l=(target-y)**2
    #Back propogation
    dl_dy=(y-target)*2

    grad_w1=dl_dy*w2*x
    grad_w2=dl_dy*h

    #grad descent
    w1=w1-(lr*(grad_w1))
    w2=w2-(lr*(grad_w2))

    print(epoch,y,l)

print("Final predtiction",x*w1*w2)
