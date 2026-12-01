#!/usr/bin/env python
# coding: utf-8

# In[2]:


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os


# In[3]:


sns.set_style("whitegrid")


# In[6]:


df=pd.read_csv("C:\\Users\\Dell\\Downloads\\heart.csv")


# In[10]:


df.head()


# In[12]:


df.shape


# In[15]:


df.info()


# In[14]:


df.describe()


# In[16]:


df.isnull().sum()


# In[17]:


sns.histplot(df["age"])


# In[22]:


sns.boxplot(x="chol",y="trestbps",data=df)


# In[23]:


sns.countplot(x=df["chol"])


# In[24]:


plt.figure(figsize=(8,5))
sns.boxplot(data=df,x="target",y="thalach")
plt.title("Max heart rate vs disease")
plt.xlabel("Heart disease(0=no,1=yes)")
plt.ylabel("Max heart rate")
plt.show()


# In[25]:


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os


# In[26]:


sns.set_style("whitegrid")


# In[27]:


sns.set_style("whitegrid")
df=pd.read_csv("C:\\Users\\Dell\\Downloads\\matches.csv")


# In[28]:


df.head()


# In[29]:


df.shape


# In[30]:


df.info()


# In[31]:


df.describe()


# In[32]:


df.isnull().sum()


# In[33]:


sns.histplot(df["player_of_match"])


# In[41]:


plt.figure(figsize=(8,5))
sns.boxplot(data=df,x="result_margin",y="target_runs")
plt.title("IPL match prediction")
plt.xlabel("result_margin")
plt.ylabel("Target_runs")
plt.show()


# In[44]:


sns.boxplot(x="target_overs",y="target_runs",data=df)


# In[45]:


sns.countplot(x=df["result_margin"])


# In[53]:


sns.heatmap(df[["target_overs"]],annot=True,cmap="pink")
plt.show()


# In[54]:


sns.violinplot(y=df["target_overs"], color="hotpink")
plt.title("Target Overs - Violin Plot")
plt.show()


# In[55]:


sns.lineplot(x=df.index, y=df["target_overs"], marker="o", color="deeppink")
plt.title("Target Overs - Line Plot")
plt.show()


# In[57]:


sns.scatterplot(x=df.index, y=df["target_overs"], color="purple")
plt.title("Target Overs - Scatter Plot")
plt.show()


# In[58]:


sns.countplot(x=df["target_overs"], color="pink")
plt.title("Target Overs Count")
plt.xticks(rotation=45)
plt.show()


# In[59]:


sns.kdeplot(df["target_overs"], fill=True, color="deeppink")
plt.title("Target Overs Density")
plt.show()


# In[60]:


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os


# In[62]:


sns.set_style("whitegrid")


# In[64]:


import pandas as pd

df = pd.read_csv("C:\\Users\\Dell\\Downloads\\p19.csv",encoding='latin1')

df.head()


# In[65]:


df.shape


# In[66]:


df.info()


# In[67]:


df.describe()


# In[68]:


df.isnull().sum()


# In[69]:


sns.histplot(df["v1"])


# In[71]:


df['v1'] = pd.to_numeric(df['v1'], errors='coerce')
df['v2'] = pd.to_numeric(df['v2'], errors='coerce')


# In[73]:


print(df['v1'].unique()[:10])
print(df['v2'].unique()[:10])


# In[74]:


df['v1'] = pd.to_numeric(df['v1'], errors='coerce')
df['v2'] = pd.to_numeric(df['v2'], errors='coerce')

df = df.dropna(subset=['v1', 'v2'])

print(df.shape)


# In[75]:


plt.figure(figsize=(8,5))

sns.boxplot(x=df['v1'], y=df['v2'], color='skyblue')

plt.title("IPL match prediction")
plt.xlabel("V1")
plt.ylabel("V2")
plt.show()


# In[ ]:




