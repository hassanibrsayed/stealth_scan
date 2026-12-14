exec(open('rules.py').read().split("print('all windows")[0])
e=df[(df.label=='SYN')&(pred=='NORMAL')]
print(e[['n_pkts','syn','rst','ack','timing']].value_counts().to_string())
