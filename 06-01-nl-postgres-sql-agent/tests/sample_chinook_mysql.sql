-- Tiny sample in the same style as the real Chinook MySQL dump (used by tests).
DROP DATABASE IF EXISTS `Chinook`;
CREATE DATABASE `Chinook`;
USE `Chinook`;

/*!40101 SET NAMES utf8 */;

CREATE TABLE `Album`
(
    `AlbumId` INT NOT NULL AUTO_INCREMENT,
    `Title` NVARCHAR(160) NOT NULL,
    `ArtistId` INT NOT NULL,
    CONSTRAINT `PK_Album` PRIMARY KEY  (`AlbumId`)
);

CREATE TABLE `Artist`
(
    `ArtistId` INT NOT NULL AUTO_INCREMENT,
    `Name` NVARCHAR(120),
    CONSTRAINT `PK_Artist` PRIMARY KEY  (`ArtistId`)
);

CREATE TABLE `Invoice`
(
    `InvoiceId` INT NOT NULL AUTO_INCREMENT,
    `InvoiceDate` DATETIME NOT NULL,
    `Total` NUMERIC(10,2) NOT NULL,
    `Note` TEXT,
    CONSTRAINT `PK_Invoice` PRIMARY KEY  (`InvoiceId`),
    KEY `IFK_InvoiceDate` (`InvoiceDate`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;

INSERT INTO `Artist` (`ArtistId`, `Name`) VALUES (1, N'AC/DC');
INSERT INTO `Artist` (`ArtistId`, `Name`) VALUES (2, N'Guns N'' Roses');
INSERT INTO `Artist` (`ArtistId`, `Name`) VALUES (3, 'Bj\'ork; the "semi" colon');
INSERT INTO `Album` (`AlbumId`, `Title`, `ArtistId`) VALUES (1, N'For Those About To Rock', 1);
INSERT INTO `Album` (`AlbumId`, `Title`, `ArtistId`) VALUES (2, N'Appetite for Destruction', 2);
INSERT INTO `Invoice` (`InvoiceId`, `InvoiceDate`, `Total`, `Note`) VALUES (1, '2009-01-01 00:00:00', 1.98, 'line1\nline2 back\\slash');

CREATE INDEX `IFK_AlbumArtistId` ON `Album` (`ArtistId`);
ALTER TABLE `Album` ADD CONSTRAINT `FK_AlbumArtistId` FOREIGN KEY (`ArtistId`) REFERENCES `Artist` (`ArtistId`) ON DELETE NO ACTION ON UPDATE NO ACTION;
