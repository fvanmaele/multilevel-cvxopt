library(readr)
condest <- read_csv('condest_ATA_64.dat')
condest_quad <- read_csv('condest_ATA_64_quad.dat')

library(ggplot2)
condest$idx = seq.int(nrow(condest))
condest_quad$idx = seq.int(nrow(condest_quad))

ggplot(condest, aes(x=idx, y=min_max)) + geom_line() + xlab('k') + ylab('condest') + theme_bw()
ggplot(condest_quad, aes(x=idx, y=min_max)) + geom_line() + xlab('k') + ylab('condest') + theme_bw()
